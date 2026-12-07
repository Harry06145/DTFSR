#!/usr/bin/env bash
# Train the DTFSR adapter student on top of a frozen teacher.
#   NGPU=4 bash scripts/train_student.sh configs/student_wfi_2x.yaml
set -euo pipefail

CONFIG=${1:-configs/student_wfi_2x.yaml}
NGPU=${NGPU:-1}

if [ "$NGPU" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPU" -m flow_matching_student.train_student --config "$CONFIG"
else
  python -m flow_matching_student.train_student --config "$CONFIG"
fi
