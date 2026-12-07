"""THE standard 6-metric set for baseline comparison (no FID / KID anymore).

    SWD_grad    sliced Wasserstein distance on oriented-gradient features  (lower better)
    MMD_grad    RBF-MMD on the same features                               (lower better)
    SSIM        structure similarity vs the input A upsampled to 1280      (higher better)
    MUSIQ       NR-IQA, SPAQ checkpoint                                    (higher better)
    NIMA        NR-IQA, AVA MOS                                            (higher better)
    MANIQA      NR-IQA, PIPAL MOS (ViT)                                    (higher better)

Usage
    python metrics6.py --dir ZSSR=/path/to/out_1280 --dir KG=/path/to/out_1280
    python metrics6.py --dir DTFSR_6k=... --out /path/metrics6.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import gaussian_filter

# ---------- offline IQA stack (see iqa_learned_eval.py for the why) ----------
import timm

_orig_create_model = timm.create_model


def _create_model(*args, **kwargs):
    kwargs["pretrained"] = False
    return _orig_create_model(*args, **kwargs)


timm.create_model = _create_model

import pyiqa  # noqa: E402
import pyiqa.archs.arch_util as au  # noqa: E402

_orig_lpn = au.load_pretrained_network


def _lpn(net, model_path, strict=True, weight_keys=None):
    if weight_keys is not None:
        sd = torch.load(model_path, map_location="cpu", weights_only=False)
        if not (isinstance(sd, dict) and weight_keys in sd):
            weight_keys = None
        del sd
    return _orig_lpn(net, model_path, strict, weight_keys)


au.load_pretrained_network = _lpn
import pyiqa.archs.maniqa_arch as _ma  # noqa: E402

_ma.load_pretrained_network = _lpn

WEIGHTS = Path(os.environ.get("DTFSR_IQA_WEIGHTS", "weights/iqa"))


def load01(p: Path) -> np.ndarray:
    x = np.asarray(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
    if x.ndim == 3:
        x = x.mean(-1)
    x = x.astype(np.float64)
    return x / (65535.0 if x.max() > 255.5 else 255.0)


def up1280(x: np.ndarray) -> np.ndarray:
    im = Image.fromarray((x * 255.0).round().clip(0, 255).astype(np.uint8))
    return np.asarray(im.resize((1280, 1024), Image.BICUBIC), np.float64) / 255.0


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1 = gaussian_filter(a, sigma, mode="reflect")
    mu2 = gaussian_filter(b, sigma, mode="reflect")
    s11 = gaussian_filter(a * a, sigma, mode="reflect") - mu1 * mu1
    s22 = gaussian_filter(b * b, sigma, mode="reflect") - mu2 * mu2
    s12 = gaussian_filter(a * b, sigma, mode="reflect") - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2)
    return float((num / den).mean())


def patches(x: np.ndarray, k: int = 16, stride: int = 16, per_img: int = 120,
            rng=None) -> np.ndarray:
    h, w = x.shape
    out = [x[y:y + k, xx:xx + k].ravel()
           for y in range(0, h - k + 1, stride)
           for xx in range(0, w - k + 1, stride)]
    out = np.asarray(out)
    if per_img and len(out) > per_img:
        out = out[rng.choice(len(out), per_img, replace=False)]
    return out - out.mean(axis=1, keepdims=True)


def grad_feats(x: np.ndarray, per_img: int = 120, rng=None) -> np.ndarray:
    feats = []
    for th in (0, 45, 90, 135):
        k = cv2.getGaborKernel((15, 15), 2.0, np.deg2rad(th), 8.0, 0.5, 0, ktype=cv2.CV_64F)
        feats.append(np.abs(cv2.filter2D(x, cv2.CV_64F, k))[::8, ::8].ravel())
    F = np.stack(feats, axis=1)
    if len(F) > per_img:
        F = F[rng.choice(len(F), per_img, replace=False)]
    return F


def swd(a: np.ndarray, b: np.ndarray, n_proj: int = 128, rng=None) -> float:
    P = rng.normal(size=(a.shape[1], n_proj))
    P /= np.linalg.norm(P, axis=0, keepdims=True)
    pa, pb = np.sort(a @ P, axis=0), np.sort(b @ P, axis=0)
    return float(np.mean(np.abs(pa - pb)))


def _sqdist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xx = np.sum(x * x, axis=1)[:, None]
    yy = np.sum(y * y, axis=1)[None, :]
    return np.clip(xx + yy - 2.0 * (x @ y.T), 0.0, None)


def mmd(a: np.ndarray, b: np.ndarray, maxn: int = 2000, rng=None) -> float:
    rng = rng or np.random.RandomState(0)
    if len(a) > maxn:
        a = a[rng.choice(len(a), maxn, replace=False)]
    if len(b) > maxn:
        b = b[rng.choice(len(b), maxn, replace=False)]
    d2 = _sqdist(a[:400], b[:400])
    pos = d2[d2 > 0]
    gamma = 1.0 / (2.0 * float(np.median(pos))) if pos.size else 1.0
    k = lambda x, y: np.exp(-gamma * _sqdist(x, y))       # noqa: E731
    return float(k(a, a).mean() + k(b, b).mean() - 2.0 * k(a, b).mean())


def build_models(dev, weights_dir: Path):
    from pyiqa.archs.nima_arch import NIMA

    models = {
        "nima": NIMA(base_model_name="vgg16", train_dataset="ava",
                     pretrained_model_path=str(weights_dir / "NIMA_VGG16_ava-dc4e8265.pth")
                     ).eval().to(dev),
        "maniqa": pyiqa.create_metric(
            "maniqa", device=dev,
            pretrained_model_path=str(weights_dir / "MANIQA_PIPAL-ae6d356b.pth")).eval(),
        "musiq": pyiqa.create_metric(
            "musiq", device=dev,
            pretrained_model_path=str(weights_dir / "musiq_spaq_ckpt-358bb6af.pth")).eval(),
    }
    return models


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True, help="label=path")
    ap.add_argument("--ref", default="", help="folder with the real NIR-IIb frames on the target grid")
    ap.add_argument("--root", required=True, help="dataset root (<root>/<split>/{A,B})")
    ap.add_argument("--split", default="test")
    ap.add_argument("--target-hw", nargs=2, type=int, default=(1024, 1280), metavar=("H", "W"))
    ap.add_argument("--weights-dir", default=str(WEIGHTS),
                    help="folder with NIMA/MUSIQ/MANIQA checkpoints")
    ap.add_argument("--n-swd", type=int, default=60, help="images used for SWD/MMD")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device(args.device)
    rng = np.random.RandomState(0)
    models = build_models(dev, Path(args.weights_dir))

    a_root = Path(args.root) / args.split / "A"
    ref_dir = Path(args.ref) if args.ref else Path(args.root) / args.split / "B"
    ref_files = sorted(ref_dir.glob("*.png"))[: args.n_swd]
    target = tuple(int(v) for v in args.target_hw)

    def load_grid(p: Path) -> np.ndarray:
        x = load01(p)
        return up1280(x) if x.shape != target else x

    ref_grad = np.vstack([grad_feats(load_grid(p), rng=rng) for p in ref_files])
    print(f"reference {ref_dir}: {len(ref_files)} imgs, {ref_grad.shape[0]} grad features",
          flush=True)

    tf = T.Compose([T.Grayscale(num_output_channels=3), T.ToTensor()])
    out = {}
    print(f"\n{'method':<12}{'SWD_grad':>10}{'MMD_grad':>11}{'SSIM':>8}"
          f"{'MUSIQ':>8}{'NIMA':>8}{'MANIQA':>9}", flush=True)
    for spec in args.dir:
        label, path = spec.split("=", 1)
        rng = np.random.RandomState(0)          # per-method reseed: reproducible numbers
        files = sorted(Path(path).glob("*.png"))
        sub = files[: args.n_swd]
        g = np.vstack([grad_feats(load01(p), rng=rng) for p in sub])

        ssims = [ssim(up1280(load01(p)), up1280(load01(a_root / p.name))) for p in files]
        vals = {"musiq": [], "nima": [], "maniqa": []}
        with torch.no_grad():
            for p in files:
                x = tf(Image.open(p).convert("L")).unsqueeze(0).to(dev)
                for k, m in models.items():
                    vals[k].append(float(torch.as_tensor(m(x)).detach().cpu().reshape(-1)[0]))

        res = {
            "swd_grad": swd(g, ref_grad, rng=rng),
            "mmd_grad": mmd(g, ref_grad, rng=rng),
            "ssim": float(np.mean(ssims)),
            "ssim_std": float(np.std(ssims)),
            "musiq": float(np.mean(vals["musiq"])),
            "nima": float(np.mean(vals["nima"])),
            "maniqa": float(np.mean(vals["maniqa"])),
            "n": len(files),
        }
        out[label] = res
        print(f"{label:<12}{res['swd_grad']:>10.4f}{res['mmd_grad']:>11.5f}"
              f"{res['ssim']:>8.4f}{res['musiq']:>8.2f}{res['nima']:>8.3f}"
              f"{res['maniqa']:>9.4f}", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
