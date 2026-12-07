#!/usr/bin/env bash
# Train the flow-matching teacher of the NIR-IIb window.
#   NGPU=4 bash scripts/train_teacher.sh configs/teacher_wfi.yaml
set -euo pipefail

CONFIG=${1:-configs/teacher_wfi.yaml}
NGPU=${NGPU:-1}

if [ "$NGPU" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPU" -m flow_matching_teacher.train_fm_teacher --config "$CONFIG"
else
  python -m flow_matching_teacher.train_fm_teacher --config "$CONFIG"
fi
