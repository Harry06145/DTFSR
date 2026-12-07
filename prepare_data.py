"""Build the unpaired cross-window data layout used by this release.

The loader expects

    <root>/<split>/<A|B>/*.png

with ``split`` in {train, val, test} and ``A``/``B`` the two spectral windows.
The two windows are *unpaired*: a frame in ``A`` and a frame in ``B`` never show
the same scene, so no file-name correspondence is assumed.

Example
-------
    python scripts/prepare_data.py --a-frames /data/wfi/A --b-frames /data/wfi/B \
        --out /data/wfi_unpaired --val-frac 0.1 --test-frac 0.1

Images are converted to 8-bit grayscale PNG; ``--size`` optionally resizes them
before writing (the training configs resize on the fly anyway, so it is usually
better to keep the native resolution).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _frames(folder: Path):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"no image files found under {folder}")
    return files


def _save(src: Path, dst: Path, size):
    img = Image.open(src).convert("L")
    if size is not None:
        img = img.resize(size, Image.BICUBIC)
    img.save(dst)


def _split(files, val_frac, test_frac, rng):
    files = list(files)
    rng.shuffle(files)
    n = len(files)
    n_test = max(1, int(round(n * test_frac))) if test_frac > 0 else 0
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    test = files[:n_test]
    val = files[n_test:n_test + n_val]
    train = files[n_test + n_val:]
    return {"train": train, "val": val, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-frames", required=True, help="folder with NIR-IIa frames")
    ap.add_argument("--b-frames", required=True, help="folder with NIR-IIb frames")
    ap.add_argument("--out", required=True, help="output root")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--size", nargs=2, type=int, default=None, metavar=("H", "W"))
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    size = tuple(args.size) if args.size else None

    for domain, folder in (("A", args.a_frames), ("B", args.b_frames)):
        files = _frames(Path(folder))
        splits = _split(files, args.val_frac, args.test_frac, rng)
        for split, items in splits.items():
            dst_dir = out / split / domain
            dst_dir.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(items):
                _save(src, dst_dir / f"{domain}_{i:05d}.png", size)
            print(f"{split:>5s}/{domain}: {len(items)} frames")

    print(f"\nlayout written to {out}")
    print("point data.root in the configs at this path")


if __name__ == "__main__":
    main()
