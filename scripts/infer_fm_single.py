"""Run one FM adapter translation and save 16-bit, 8-bit, and side-by-side PNGs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching_student.fm_utils import build_fm_student, sdedit_flow_translate
from nir_translate.config import load_config
from nir_translate.data import load_image


def to_uint16(image: torch.Tensor) -> np.ndarray:
    array = ((image[0, 0].float().clamp(-1, 1) + 1.0) * 32767.5).round()
    return array.clamp(0, 65535).to(torch.int16).cpu().numpy()


def to_uint8(image: torch.Tensor) -> np.ndarray:
    array = ((image[0, 0].float().clamp(-1, 1) + 1.0) * 127.5).round()
    return array.clamp(0, 255).byte().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--weights", choices=("model", "ema"), default="model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--t-start", type=float, default=0.4)
    parser.add_argument("--k-steps", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=1.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = load_config(args.config, ["data.num_workers=0", "data.augment=false"])
    source = load_image(
        args.input, config.data.image_size, config.data.resize_mode, config.data.channels
    ).unsqueeze(0).to(device)

    checkpoint = torch.load(args.student, map_location="cpu", weights_only=False)
    state = checkpoint.get(args.weights)
    if state is None:
        raise KeyError(f"No {args.weights!r} weights in {args.student}")
    model = build_fm_student(config, device).eval()
    model.load_state_dict({key: value.to(device) for key, value in state.items()})

    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(source.shape, device=device, dtype=source.dtype, generator=generator)
    with torch.no_grad():
        output = sdedit_flow_translate(
            model, source, t_start=args.t_start, k_steps=args.k_steps,
            t_scale=1000.0, guidance=args.guidance,
            checkpoint_steps=False, noise=noise,
        ).clamp(-1.0, 1.0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    Image.fromarray(to_uint16(output).view(np.uint16), mode="I;16").save(
        out_dir / f"{stem}_{args.weights}.png"
    )
    source_u8 = to_uint8(source)
    output_u8 = to_uint8(output)
    Image.fromarray(output_u8).save(out_dir / f"{stem}_{args.weights}_preview.png")

    height, width = source_u8.shape
    canvas = Image.new("L", (width * 2 + 12, height + 24), 0)
    canvas.paste(Image.fromarray(source_u8), (0, 24))
    canvas.paste(Image.fromarray(output_u8), (width + 12, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "input", fill=255)
    draw.text((width + 16, 4), f"output ({args.weights})", fill=255)
    canvas.save(out_dir / f"{stem}_{args.weights}_compare.png")

    stats = {
        "input": args.input,
        "student": args.student,
        "weights": args.weights,
        "seed": args.seed,
        "t_start": args.t_start,
        "k_steps": args.k_steps,
        "guidance": args.guidance,
        "mean": float(output.mean()),
        "std": float(output.std()),
        "p99": float(torch.quantile(output.flatten(), 0.99)),
    }
    (out_dir / f"{stem}_{args.weights}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
