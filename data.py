"""Data pipeline for the unpaired NIR-I (domain A) -> NIR-II (domain B) task.

The dataset ships two independent folders per split, ``A/`` (NIR-I window) and
``B/`` (NIR-II window).  They are *unpaired*: only the file names may overlap,
the images themselves are not registered acquisitions of the same scene.  When
``cfg.data.paired`` is set we fall back to the (possibly empty) intersection of
file names, which is useful for reporting PSNR/SSIM style metrics on the subset
that does share a name.
"""
from __future__ import annotations

import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .config import DataConfig

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _list_images(folder: str, ext: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Domain folder not found: {folder}")
    names = [
        n for n in os.listdir(folder)
        if n.lower().endswith(ext.lower()) or n.lower().endswith(IMAGE_EXTS)
    ]
    names.sort()
    return [os.path.join(folder, n) for n in names]


def _resize_and_fit(img: Image.Image, size: Tuple[int, int], mode: str) -> Image.Image:
    """Resize a PIL image to ``size`` = (H, W) following ``mode``."""
    target_h, target_w = size
    if mode == "none":
        # Keep the native resolution; only pad if the file does not already match.
        if img.size == (target_w, target_h):
            return img
        return _resize_and_fit(img, size, "pad")
    if mode == "resize":
        return img.resize((target_w, target_h), Image.BILINEAR)
    if mode == "crop":
        w, h = img.size
        scale = max(target_w / w, target_h / h)
        new_w, new_h = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        return img.crop((left, top, left + target_w, top + target_h))
    if mode == "pad":
        w, h = img.size
        scale = min(target_w / w, target_h / h)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new(img.mode, (target_w, target_h), color=0)
        canvas.paste(img, ((target_w - new_w) // 2, (target_h - new_h) // 2))
        return canvas
    raise ValueError(f"Unknown resize_mode: {mode!r}")


def _sr_degrade(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Simulate a ``factor``-times lower-resolution observation of ``x``.

    The image is area-downsampled (anti-aliased) and then bicubic-upsampled
    back to its original size.  This keeps the tensor shape unchanged while
    removing the high-frequency content the SR model must reconstruct.
    """
    factor = int(factor)
    if factor <= 1:
        return x
    h, w = x.shape[-2:]
    small_h, small_w = max(1, h // factor), max(1, w // factor)
    small = F.interpolate(x.unsqueeze(0), size=(small_h, small_w), mode="area").squeeze(0)
    return F.interpolate(
        small.unsqueeze(0), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze(0)


def load_image(path: str, size: Tuple[int, int], mode: str, channels: int = 1) -> torch.Tensor:
    """Load an image as a float tensor in [-1, 1] with shape (C, H, W).

    ``mode="resize"`` is done in float with bicubic + antialias.  The previous
    version called ``Image.convert("L")`` first, which truncated 16-bit frames to
    8 bit *before* the 2x upsample, and then used bilinear -- both lose high
    frequencies that the 1280x1024 setup needs.
    """
    img = Image.open(path)
    if mode == "resize":
        if img.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
            arr = np.asarray(img).astype(np.float32)
            top = float(arr.max()) if arr.size else 0.0
            arr = arr / (65535.0 if top > 255.5 else 255.0)
        elif img.mode == "F":
            arr = np.asarray(img).astype(np.float32)
            if float(arr.max()) > 1.5:
                arr = arr / 255.0
        else:
            img = img.convert("L" if channels == 1 else "RGB")
            arr = np.asarray(img).astype(np.float32) / 255.0
        x = torch.from_numpy(arr * 2.0 - 1.0)
        if x.dim() == 2:
            x = x[None]
        else:
            x = x.permute(2, 0, 1)
        x = F.interpolate(x[None], size=(int(size[0]), int(size[1])),
                          mode="bicubic", antialias=True)[0]
        # cubic kernels overshoot at hard edges; the model expects [-1, 1]
        return x.clamp(-1.0, 1.0).contiguous()

    img = img.convert("L" if channels == 1 else "RGB")
    img = _resize_and_fit(img, size, mode)
    arr = np.asarray(img, dtype=np.float32) / 255.0        # [0, 1]
    arr = arr * 2.0 - 1.0                                  # [-1, 1]
    if arr.ndim == 2:
        arr = arr[None, ...]
    else:
        arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr.copy())


class NIRTranslationDataset(Dataset):
    """Yields ``{'a': ..., 'b': ..., 'name_a': ..., 'name_b': ...}``.

    Unpaired mode: length is ``max(len(A), len(B))`` and A/B samples are drawn
    independently (shuffle the DataLoader to randomise the pairing).
    Paired mode: length is the number of shared file names.
    """

    def __init__(
        self,
        cfg: DataConfig,
        split: str,
        pair: bool = False,
        augment: Optional[bool] = None,
        limit: Optional[int] = None,
        domains: Tuple[str, ...] = ("a", "b"),
    ) -> None:
        self.cfg = cfg
        self.size = cfg.image_size if isinstance(cfg.image_size, tuple) else (cfg.image_size, cfg.image_size)
        self.mode = cfg.resize_mode
        self.channels = cfg.channels
        self.pair = pair
        self.augment = cfg.augment if augment is None else augment
        self.domains = tuple(domains)

        dir_a = os.path.join(cfg.root, split, cfg.domain_a)
        dir_b = os.path.join(cfg.root, split, cfg.domain_b)
        self.files_a = _list_images(dir_a, cfg.ext)
        self.files_b = _list_images(dir_b, cfg.ext)
        if len(self.files_a) == 0 or len(self.files_b) == 0:
            raise RuntimeError(f"Empty domain folder(s) for split={split!r}: {dir_a}, {dir_b}")

        if self.pair:
            map_b = {os.path.basename(p): p for p in self.files_b}
            self.pairs = [(p, map_b[os.path.basename(p)]) for p in self.files_a
                          if os.path.basename(p) in map_b]
            if len(self.pairs) == 0:
                raise RuntimeError(f"No shared file names between A and B in split={split!r}")
        else:
            self.pairs = None

        if limit is not None:
            if self.pairs is not None:
                self.pairs = self.pairs[:limit]
            else:
                self.files_a = self.files_a[:limit]
                self.files_b = self.files_b[:limit]

    def __len__(self) -> int:
        if self.pairs is not None:
            return len(self.pairs)
        return max(len(self.files_a), len(self.files_b))

    def _augment(self, a: torch.Tensor, b: torch.Tensor, coupled: bool):
        if not self.augment:
            return a, b
        if coupled:
            if random.random() < 0.5:
                a, b = torch.flip(a, dims=[2]), torch.flip(b, dims=[2])
            if random.random() < 0.5:
                a, b = torch.flip(a, dims=[1]), torch.flip(b, dims=[1])
        else:
            if random.random() < 0.5:
                a = torch.flip(a, dims=[2])
            if random.random() < 0.5:
                b = torch.flip(b, dims=[2])
            if random.random() < 0.5:
                a = torch.flip(a, dims=[1])
            if random.random() < 0.5:
                b = torch.flip(b, dims=[1])
        return a, b

    def __getitem__(self, index: int) -> Dict:
        if self.pairs is not None:
            path_a, path_b = self.pairs[index % len(self.pairs)]
            coupled = True
        else:
            path_a = self.files_a[index % len(self.files_a)]
            path_b = self.files_b[index % len(self.files_b)]
            coupled = False

        a = load_image(path_a, self.size, self.mode, self.channels) if "a" in self.domains else None
        b = load_image(path_b, self.size, self.mode, self.channels) if "b" in self.domains else None
        if a is not None:
            a = _sr_degrade(a, self.cfg.sr_factor)
        if a is not None and b is not None:
            a, b = self._augment(a, b, coupled)
        elif a is not None:
            a = self._augment(a, a, True)[0]
        elif b is not None:
            b = self._augment(b, b, True)[1]

        out = {"name_a": os.path.basename(path_a), "name_b": os.path.basename(path_b),
               "path_a": path_a, "path_b": path_b}
        if a is not None:
            out["a"] = a
        if b is not None:
            out["b"] = b
        return out


def build_dataset(cfg: DataConfig, split: str, pair: bool = False, **kwargs) -> NIRTranslationDataset:
    return NIRTranslationDataset(cfg, split, pair=pair, **kwargs)


def build_loader(
    cfg: DataConfig,
    split: str,
    pair: bool = False,
    shuffle: bool = True,
    batch_size: int = 8,
    drop_last: bool = False,
    num_workers: Optional[int] = None,
    sampler: Optional[torch.utils.data.Sampler] = None,
    dataset: Optional[Dataset] = None,
    **kwargs,
) -> DataLoader:
    if dataset is None:
        kwargs.setdefault("limit", cfg.limit)
        ds = build_dataset(cfg, split, pair=pair, **kwargs)
    else:
        ds = dataset
    nw = cfg.num_workers if num_workers is None else num_workers
    if sampler is not None:
        shuffle = False
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=nw,
        pin_memory=cfg.pin_memory,
        drop_last=drop_last,
        persistent_workers=nw > 0,
    )
