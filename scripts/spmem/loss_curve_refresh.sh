#!/usr/bin/env bash
# Regenerate the finetune loss curve periodically so it is current whenever the
# operator looks, without needing to run anything by hand.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
INTERVAL="${INTERVAL:-1800}"
LOG="${LOG:-logs/train/full_run.log}"
OUT="${OUT:-outputs/spmem_train/loss_curve.png}"
while true; do
  scripts/spmem/py3db scripts/spmem/plot_loss.py --log "$LOG" --out "$OUT" \
    > logs/train/loss_summary.txt 2>&1 || true
  sleep "$INTERVAL"
done
