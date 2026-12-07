"""Evaluate the 2x model on the whole test/A split (no GT at 1280x1024).

What can honestly be measured:
  * distribution: mean / std / p99 / hp_std of the output vs real B (downsampled
    to 640 so both live on the same grid -- still unpaired, distribution only);
  * structure: gradient-direction cosine between output and input A, plus the
    gradient-magnitude ratio (is structure kept / boosted / washed out);
  * per-image stats dump + the 1280x1024 outputs themselves.

    python scripts/eval_test_2x.py --config configs/fm_student_tophat_2x_1024_cycle.yaml \
        --student .../fm_student_step006000.pt --out eval/student
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching_student.fm_utils import build_fm_student, sdedit_flow_translate  # noqa: E402
from nir_translate.config import load_config  # noqa: E402
from nir_translate.data import load_image  # noqa: E402


def load_gray(path: str) -> torch.Tensor:
    """Native-resolution grey image in [-1, 1], shape (1, H, W)."""
    im = Image.open(path).convert("L")
    a = np.asarray(im).astype(np.float32) / 255.0
    return torch.from_numpy(a * 2.0 - 1.0)[None]


def stats(x: torch.Tensor) -> dict:
    x4 = x if x.dim() == 4 else x[None]
    xf = x4.float()
    hp = float((xf - F.avg_pool2d(xf, 5, 1, 2)).std())
    return {"mean": float(xf.mean()), "std": float(xf.std()),
            "p99": float(torch.quantile(xf.flatten(), 0.99)), "hp_std": hp}


def sobel(x: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                     device=x.device, dtype=x.dtype)[None, None] / 8.0
    gx = F.conv2d(x, k, padding=1)
    gy = F.conv2d(x, k.transpose(-1, -2), padding=1)
    return torch.cat([gx, gy], dim=1)


def grad_cos(a: torch.Tensor, b: torch.Tensor, tau: float = 0.01, eps: float = 1e-6) -> float:
    ga, gb = sobel(a), sobel(b)
    ma = ga.norm(dim=1, keepdim=True) + eps
    mb = gb.norm(dim=1, keepdim=True) + eps
    cos = (ga * gb).sum(1, keepdim=True) / (ma * mb)
    w = (mb > tau).float()
    return float(((1.0 - cos) * w).sum() / (w.sum() + eps))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--weights", choices=("model", "ema"), default="ema")
    ap.add_argument("--root", default=None, help="dataset root; defaults to data.root in the config")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="0 = all")
    ap.add_argument("--t-start", type=float, default=0.4)
    ap.add_argument("--k-steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--save-out", action="store_true")
    ap.add_argument("--out", default="eval/student")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    cfg = load_config(args.config, ["data.num_workers=0", "data.augment=false"])
    model = build_fm_student(cfg, dev).eval()
    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    model.load_state_dict({k: v.to(dev) for k, v in ck[args.weights].items()})

    root = Path(args.root or cfg.data.root)
    a_dir = root / args.split / "A"
    b_dir = root / args.split / "B"
    a_files = sorted(a_dir.glob("*.png"))
    b_files = sorted(b_dir.glob("*.png"))
    if args.n:
        a_files = a_files[: args.n]

    out_root = Path(args.out)
    (out_root / "out_1280").mkdir(parents=True, exist_ok=True)

    rows = []
    # reference: real B on its native 640x512 grid
    b_stats = [stats(load_gray(str(p))) for p in b_files]
    b_ref = {k: float(np.mean([s[k] for s in b_stats])) for k in b_stats[0]}

    for i, p in enumerate(a_files):
        src = load_image(str(p), cfg.data.image_size, cfg.data.resize_mode,
                         cfg.data.channels).unsqueeze(0).to(dev)
        gen = torch.Generator(device=dev).manual_seed(1234)
        noise = torch.randn(src.shape, device=dev, dtype=src.dtype, generator=gen)
        with torch.no_grad():
            out = sdedit_flow_translate(
                model, src, t_start=args.t_start, k_steps=args.k_steps, t_scale=1000.0,
                guidance=args.guidance,
                checkpoint_steps=False, noise=noise).clamp(-1.0, 1.0)
        a640 = load_gray(str(p)).to(dev)[None]
        out640 = F.interpolate(out, size=a640.shape[-2:], mode="area")
        row = {"name": p.stem,
               "in1280": stats(src), "out1280": stats(out),
               "in640": stats(a640), "out640": stats(out640),
               "grad_mismatch": grad_cos(out640, a640),
               "grad_ratio": float((sobel(out640).norm(dim=1).mean()
                                    / sobel(a640).norm(dim=1).mean().clamp_min(1e-8)).item())}
        rows.append(row)
        if args.save_out:
            img = ((out[0, 0].float().clamp(-1, 1) + 1.0) * 127.5).round()
            Image.fromarray(img.byte().cpu().numpy()).save(out_root / "out_1280" / f"{p.stem}.png")
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(a_files)}", flush=True)

    keys = ("mean", "std", "p99", "hp_std")
    agg = lambda sub, k: float(np.mean([r[sub][k] for r in rows]))
    summary = {
        "n": len(rows), "ckpt": args.student, "weights": args.weights,
        "t_start": args.t_start, "k_steps": args.k_steps,
        "A_1280": {k: agg("in1280", k) for k in keys},
        "out_1280": {k: agg("out1280", k) for k in keys},
        "A_640": {k: agg("in640", k) for k in keys},
        "out_640": {k: agg("out640", k) for k in keys},
        "B_640": b_ref,
        "grad_mismatch": float(np.mean([r["grad_mismatch"] for r in rows])),
        "grad_ratio": float(np.mean([r["grad_ratio"] for r in rows])),
    }
    print(f"\n{'':<10}{'mean':>8}{'std':>8}{'p99':>8}{'hp_std':>9}")
    for k, lbl in (("A_1280", "A@1280"), ("out_1280", "out@1280"),
                   ("A_640", "A@640"), ("out_640", "out@640↓2"), ("B_640", "real B@640")):
        s = summary[k]
        print(f"{lbl:<10}{s['mean']:>8.4f}{s['std']:>8.4f}{s['p99']:>8.4f}{s['hp_std']:>9.5f}")
    print(f"\nstruct: grad direction mismatch={summary['grad_mismatch']:.4f} "
          f"(0 = identical orientation), |grad| ratio out/A={summary['grad_ratio']:.3f}")
    (out_root / "summary.json").write_text(json.dumps(
        {"summary": summary, "per_image": rows}, indent=2) + "\n")
    print("wrote", out_root / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
