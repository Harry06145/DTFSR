"""SDEdit-style (image-to-image) sampling for the Flow Matching teacher."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw
from torchvision.utils import make_grid, save_image

from nir_translate.common import build_teacher
from nir_translate.config import load_config
from nir_translate.data import build_dataset
from nir_translate.utils import denorm, ensure_dir, resolve_device, to_uint8_image

from flow_matching_teacher.fm_utils import sample_flow_from_init, tensor_stats


def _save_labeled_grid(orig: torch.Tensor, noisy: torch.Tensor, result: torch.Tensor,
                       path: str, t_start: float) -> None:
    n = orig.shape[0]
    grid = make_grid(denorm(torch.cat([orig, noisy, result], 0)), nrow=n, padding=2)
    arr = (grid.clamp(0, 1) * 255.0 + 0.5).byte().cpu()
    if arr.shape[0] == 1:
        img = Image.fromarray(arr[0].numpy(), mode="L").convert("RGB")
    else:
        img = Image.fromarray(arr.permute(1, 2, 0).numpy())
    draw = ImageDraw.Draw(img)
    h = orig.shape[-2]
    for i, label in enumerate(("original", f"noised t={t_start:g}", "flow result")):
        draw.text((6, i * (h + 2) + 4), label, fill=(255, 80, 80))
    ensure_dir(os.path.dirname(path) or ".")
    img.save(path)


def run(args) -> str:
    with open(args.config, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    fm_cfg = raw.get("fm", {})
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(f"cuda:{args.gpu}" if args.gpu is not None else cfg.train.device)
    out_dir = ensure_dir(args.out)

    model = build_teacher(cfg, device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get("ema") if (not args.no_ema and ckpt.get("ema") is not None) else ckpt.get("model")
    model.load_state_dict(state)
    model.eval()

    split = args.split
    domain = args.domain
    ds = build_dataset(cfg.data, split, domains=(domain,), augment=False, limit=args.limit)
    files = ds.files_b if domain == "b" else ds.files_a
    files = files[: args.limit]
    key = "b" if domain == "b" else "a"
    init = torch.stack([ds[i][key] for i in range(len(files))]).to(device)

    result, noisy = sample_flow_from_init(
        model,
        init,
        t_start=args.t_start,
        steps=args.steps,
        solver=args.solver,
        t_scale=float(fm_cfg.get("t_scale", 1000.0)),
        seed=args.seed,
        progress=True,
    )

    for sub in ("originals", "noised", "results"):
        ensure_dir(os.path.join(out_dir, sub))
    for i, name in enumerate(files):
        stem = Path(name).stem
        Image.fromarray(to_uint8_image(init[i])).save(os.path.join(out_dir, "originals", f"{stem}.png"))
        Image.fromarray(to_uint8_image(noisy[i])).save(os.path.join(out_dir, "noised", f"{stem}.png"))
        Image.fromarray(to_uint8_image(result[i])).save(os.path.join(out_dir, "results", f"{stem}.png"))

    _save_labeled_grid(init, noisy, result, os.path.join(out_dir, "comparison.png"), args.t_start)
    save_image(denorm(init.clamp(-1, 1)), os.path.join(out_dir, "row_original.png"), nrow=len(files))
    save_image(denorm(noisy.clamp(-1, 1)), os.path.join(out_dir, "row_noised.png"), nrow=len(files))
    save_image(denorm(result.clamp(-1, 1)), os.path.join(out_dir, "row_result.png"), nrow=len(files))

    payload = {
        "checkpoint": args.ckpt,
        "checkpoint_step": ckpt.get("step"),
        "split": split,
        "domain": domain,
        "limit": len(files),
        "t_start": args.t_start,
        "steps": args.steps,
        "solver": args.solver,
        "seed": args.seed,
        "original": tensor_stats(init),
        "noised": tensor_stats(noisy),
        "result": tensor_stats(result),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[sdedit] t={args.t_start:g} step={ckpt.get('step')} -> {out_dir}", flush=True)
    print(f"[sdedit] orig={payload['original']} noised={payload['noised']} result={payload['result']}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="SDEdit-style FM teacher sampling.")
    parser.add_argument("--config", default="flow_matching_teacher/config.yaml")
    parser.add_argument("--ckpt", default="flow_matching_teacher/runs/fm_teacher_4gpu/checkpoints/fm_teacher_step015000.pt")
    parser.add_argument("--out", default="flow_matching_teacher/outputs/fm_teacher_sdedit_t40")
    parser.add_argument("--split", default="test")
    parser.add_argument("--domain", default="b", choices=["a", "b"])
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--t-start", type=float, default=0.40)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--solver", default="heun", choices=["euler", "heun"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[])
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()

