#!/usr/bin/env bash
# Quantitative evaluation of a trained student on the test split.
#   ROOT=/path/to/NIR-II-unpaired bash scripts/evaluate.sh <ckpt> [config]
# The IQA checkpoints (NIMA/MUSIQ/MANIQA) are read from $DTFSR_IQA_WEIGHTS.
set -euo pipefail

CKPT=${1:?usage: evaluate.sh <student checkpoint> [config]}
CONFIG=${2:-configs/student_wfi_2x.yaml}
ROOT=${ROOT:?set ROOT to the dataset root}
OUT=${OUT:-eval/student}

python scripts/eval_test_2x.py \
  --config "$CONFIG" \
  --student "$CKPT" \
  --weights ema \
  --root "$ROOT" \
  --split test \
  --save-out \
  --out "$OUT"

python scripts/metrics6.py \
  --dir "DTFSR=$OUT/out_1280" \
  --root "$ROOT" \
  --split test \
  --out "$OUT/metrics6.json"
