"""Sample an unconditional flow-matching teacher trained on NIR-II (B)."""
from __future__ import annotations

import argparse
import glob
import json
import os

import torch
import yaml
from PIL import Image

from nir_translate.common import build_teacher
from nir_translate.config import load_config
from nir_translate.data import load_image
from nir_translate.utils import ensure_dir, resolve_device, save_tensor_images, to_uint8_image

from flow_matching_teacher.fm_utils import sample_flow, tensor_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Free-sample an unconditional FM teacher.")
    parser.add_argument("--config", default="flow_matching_teacher/config.yaml")
    parser.add_argument("--ckpt", default="flow_matching_teacher/runs/fm_teacher/checkpoints/fm_teacher_last.pt")
    parser.add_argument("--out", default="flow_matching_teacher/outputs/fm_teacher")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--solver", default="heun", choices=["euler", "heun"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[])
    args = parser.parse_args()

    with open(args.config, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    fm_cfg = raw.get("fm", {})
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(cfg.train.device)
    out_dir = ensure_dir(args.out)

    model = build_teacher(cfg, device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get("ema") if (not args.no_ema and ckpt.get("ema") is not None) else ckpt.get("model")
    model.load_state_dict(state)
    model.eval()

    shape = (args.samples, cfg.data.channels, *tuple(cfg.data.image_size))
    imgs = sample_flow(
        model,
        shape,
        steps=args.steps,
        solver=args.solver,
        device=device,
        t_scale=float(fm_cfg.get("t_scale", 1000.0)),
        seed=args.seed,
        progress=True,
    )
    save_tensor_images(imgs, os.path.join(out_dir, "fm_free.png"), nrow=4)

    individual_dir = ensure_dir(os.path.join(out_dir, "fm_free_images"))
    for i, img in enumerate(imgs):
        Image.fromarray(to_uint8_image(img)).save(os.path.join(individual_dir, f"fm_{i:03d}.png"))

    # Real B row for a quick visual comparison.
    real_paths = sorted(glob.glob(os.path.join(cfg.data.root, cfg.data.val_split, cfg.data.domain_b, "*.png")))[:4]
    if real_paths:
        real = torch.stack(
            [load_image(p, cfg.data.image_size, cfg.data.resize_mode, cfg.data.channels) for p in real_paths]
        ).to(device)
        save_tensor_images(torch.cat([real, imgs[:4]], 0), os.path.join(out_dir, "fm_compare.png"), nrow=4)

    stats = tensor_stats(imgs)
    payload = {
        "checkpoint": args.ckpt,
        "step": ckpt.get("step"),
        "samples": args.samples,
        "steps": args.steps,
        "solver": args.solver,
        "seed": args.seed,
        **stats,
    }
    with open(os.path.join(out_dir, "sample_stats.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[fm] samples -> {out_dir} | {stats}", flush=True)


if __name__ == "__main__":
    main()

