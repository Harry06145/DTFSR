"""CPU-only metric suite for the 2x outputs, computed ON THE 1280x1024 GRID.

There is no ground truth at 1280x1024, so the references are built on the same
grid: input A and real B are bicubic-upsampled to 1280x1024 before comparison.
Nothing is downsampled to 640 unless you explicitly ask (--grid 640).

  distribution (output vs real B, both at the chosen grid, unpaired):
      mean / std / p95 / p99, CDF-W1, KS, hp_std
  structure (output vs input A on the same grid):
      grad-direction mismatch, |grad| ratio, SSIM

    python scripts/metrics_2x.py --out-1280 <dir>/out_1280 --grid 1280
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0 * 2.0 - 1.0


def resize(x: np.ndarray, size=(1024, 1280)) -> np.ndarray:
    im = Image.fromarray(((x + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8))
    return np.asarray(im.resize((size[1], size[0]), Image.BICUBIC), np.float32) / 127.5 - 1.0


def area_down(x: np.ndarray, f: int = 2) -> np.ndarray:
    h, w = x.shape
    return x[: h - h % f, : w - w % f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def hp_std(x: np.ndarray) -> float:
    """5x5 box high-pass std, zero padding (same convention as the torch eval)."""
    k, pad = 5, 2
    xp = np.pad(x, pad, mode="constant")
    blur = np.zeros_like(x)
    for i in range(k):
        for j in range(k):
            blur += xp[i:i + x.shape[0], j:j + x.shape[1]]
    return float((x - blur / (k * k)).std())


def sobel(x: np.ndarray):
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8.0
    xp = np.pad(x, 1, mode="reflect")
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            gx += kx[i, j] * xp[i:i + x.shape[0], j:j + x.shape[1]]
            gy += kx[j, i] * xp[i:i + x.shape[0], j:j + x.shape[1]]
    return gx, gy


def grad_stats(a: np.ndarray, b: np.ndarray, tau: float = 0.01, eps: float = 1e-6):
    """a = output, b = input A, same grid."""
    ax, ay = sobel(a)
    bx, by = sobel(b)
    ma = np.sqrt(ax * ax + ay * ay) + eps
    mb = np.sqrt(bx * bx + by * by) + eps
    cos = (ax * bx + ay * by) / (ma * mb)
    w = mb > tau
    mismatch = float(((1.0 - cos)[w]).mean()) if w.any() else float("nan")
    return mismatch, float(ma.mean() / max(mb.mean(), eps))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    k, pad = 11, 5
    ax = np.arange(k) - pad
    g = np.exp(-(ax ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()

    def blur(z):
        zp = np.pad(z, pad, mode="reflect")
        tmp = sum(g[i] * zp[i:i + z.shape[0], :] for i in range(k))
        tmp = np.pad(tmp, ((0, 0), (pad, pad)), mode="reflect")
        return sum(g[j] * tmp[:, j:j + z.shape[1]] for j in range(k))

    mu1, mu2 = blur(a), blur(b)
    s11, s22 = blur(a * a) - mu1 ** 2, blur(b * b) - mu2 ** 2
    s12 = blur(a * b) - mu1 * mu2
    return float((((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) /
                  ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))).mean())


def w1_ks(sample: np.ndarray, ref_sorted: np.ndarray):
    q = np.linspace(0.001, 0.999, 400)
    sx = np.quantile(sample, q)
    sr = np.interp(q, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
    trap = getattr(np, "trapezoid", None) or np.trapz
    w1 = float(trap(np.abs(sx - sr), q))
    grid = np.linspace(-1, 1, 512)
    cx = np.searchsorted(np.sort(sample), grid, side="right") / sample.size
    cr = np.searchsorted(ref_sorted, grid, side="right") / ref_sorted.size
    return w1, float(np.abs(cx - cr).max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-1280", required=True)
    ap.add_argument("--root", required=True, help="dataset root (<root>/<split>/{A,B})")
    ap.add_argument("--split", default="test")
    ap.add_argument("--grid", type=int, default=1280, choices=(1280, 640),
                    help="compare on the 1280x1024 grid (default) or after 2x downsampling")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_1280)
    a_dir = Path(args.root) / args.split / "A"
    b_dir = Path(args.root) / args.split / "B"
    names = sorted(p.stem for p in out_dir.glob("*.png"))
    native = args.grid == 1280
    print(f"grid = {'1280x1024 (native)' if native else '640x512 (downsampled)'}, n = {len(names)}")

    def ref_build(x640: np.ndarray) -> np.ndarray:
        return resize(x640) if native else x640

    b_imgs = [ref_build(load(p)) for p in sorted(b_dir.glob("*.png"))]
    b_px = np.concatenate([z.ravel() for z in b_imgs])
    b_sorted = np.sort(b_px)
    b_stats = {
        "mean": float(np.mean([z.mean() for z in b_imgs])),
        "std": float(np.mean([z.std() for z in b_imgs])),
        "p95": float(np.mean([np.quantile(z, 0.95) for z in b_imgs])),
        "p99": float(np.mean([np.quantile(z, 0.99) for z in b_imgs])),
        "hp_std": float(np.mean([hp_std(z) for z in b_imgs])),
    }

    rows = []
    for i, nm in enumerate(names):
        a = ref_build(load(a_dir / f"{nm}.png"))
        o = load(out_dir / f"{nm}.png")
        if o.shape != a.shape:
            o = resize(o, a.shape)
        if not native:
            a, o = area_down(a), area_down(o)
        h, w = min(a.shape[0], o.shape[0]), min(a.shape[1], o.shape[1])
        a, o = a[:h, :w], o[:h, :w]
        mis, rat = grad_stats(o, a)
        w1, ks = w1_ks(o.ravel(), b_sorted)
        rows.append({"name": nm, "mean": float(o.mean()), "std": float(o.std()),
                     "p95": float(np.quantile(o, 0.95)), "p99": float(np.quantile(o, 0.99)),
                     "hp_std": hp_std(o), "w1_vs_B": w1, "ks_vs_B": ks,
                     "grad_mismatch": mis, "grad_ratio": rat, "ssim_vs_A": ssim(o, a)})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)

    keys = ("mean", "std", "p95", "p99", "hp_std", "w1_vs_B", "ks_vs_B",
            "grad_mismatch", "grad_ratio", "ssim_vs_A")
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    print(f"\n{'':<16}{'mean':>8}{'std':>8}{'p95':>8}{'p99':>8}{'hp_std':>9}")
    print(f"{'output':<16}{agg['mean']:>8.4f}{agg['std']:>8.4f}{agg['p95']:>8.4f}"
          f"{agg['p99']:>8.4f}{agg['hp_std']:>9.5f}")
    print(f"{'real B (same grid)':<16}{b_stats['mean']:>8.4f}{b_stats['std']:>8.4f}"
          f"{b_stats['p95']:>8.4f}{b_stats['p99']:>8.4f}{b_stats['hp_std']:>9.5f}")
    print(f"\nCDF-W1 vs B = {agg['w1_vs_B']:.4f}   KS = {agg['ks_vs_B']:.4f}")
    print(f"structure vs A: mismatch {agg['grad_mismatch']:.4f}, |grad| ratio "
          f"{agg['grad_ratio']:.3f}, SSIM {agg['ssim_vs_A']:.4f}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"grid": args.grid, "summary": agg, "realB": b_stats, "per_image": rows},
            indent=2) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
