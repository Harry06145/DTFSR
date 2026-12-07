"""Utility helpers: seeding, device, EMA, logging, image IO and metrics."""
from __future__ import annotations

import csv
import math
import os
import random
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str = "auto") -> torch.device:
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class AverageMeter:
    """Tracks a running mean of a scalar."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


class CSVLogger:
    """Append-only CSV logger (a light stand-in for TensorBoard)."""

    def __init__(self, path: str, fieldnames) -> None:
        ensure_dir(os.path.dirname(path) or ".")
        self.path = path
        self.fieldnames = list(fieldnames)
        exists = os.path.exists(path)
        self._fh = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fieldnames)
        if not exists:
            self._writer.writeheader()

    def log(self, row: Dict) -> None:
        self._writer.writerow({k: row.get(k, "") for k in self.fieldnames})
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class EMAModel:
    """Exponential moving average of model parameters (for sampling stability)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                continue
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: torch.nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.shadow.items():
            state[k].copy_(v)


def denorm(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1]."""
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


def save_tensor_images(x: torch.Tensor, path: str, nrow: int = 8) -> None:
    """Save a batch of images in [-1, 1] as a single grid PNG."""
    ensure_dir(os.path.dirname(path) or ".")
    grid = make_grid(denorm(x.clamp(-1, 1)), nrow=nrow, padding=2)
    save_image(grid, path)


def to_uint8_image(x: torch.Tensor) -> np.ndarray:
    """(1|3, H, W) tensor in [-1, 1] -> (H, W) or (H, W, 3) uint8 array."""
    arr = denorm(x.detach().float().cpu()).clamp(0, 1).numpy()
    arr = (arr * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[0] == 1:
        return arr[0]
    return np.transpose(arr, (1, 2, 0))


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0) -> float:
    """PSNR for tensors in [-1, 1] (data_range defaults to the [-1,1] span)."""
    mse = F.mse_loss(pred, target)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * torch.log10(torch.tensor(data_range ** 2) / mse))


def _gaussian_window(window_size: int, sigma: float, channels: int, device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    win2d = (g.t() @ g).unsqueeze(0).unsqueeze(0)
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


@torch.no_grad()
def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    """Mean SSIM for tensors in [-1, 1]."""
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)
    c = pred.shape[1]
    win = _gaussian_window(window_size, sigma, c, pred.device)
    pad = window_size // 2
    mu1 = F.conv2d(pred, win, padding=pad, groups=c)
    mu2 = F.conv2d(target, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, win, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, win, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, win, padding=pad, groups=c) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean())


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"
