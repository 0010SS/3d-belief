#!/usr/bin/env bash
# Keep the checkpoint directory from filling the disk while training runs.
#
#   bash scripts/lyra/prune_checkpoints.sh [job] [keep]
#
# Why this exists as a separate daemon: run_finetune.sh prunes only *after* the
# training process exits, so during a long run checkpoints accumulate unchecked.
# They are **96 GB each** — measured, not the 31 GB I first assumed, because each
# holds optimizer and EMA state alongside the model. At save_iter=250 over 4000
# iterations that is 16 checkpoints; the disk dies at the third.
#
# Safety rule: only ever delete checkpoints *older* than the one named in
# `latest_checkpoint.txt`. That file is written by the trainer only once a
# checkpoint is complete, so anything newer than it is still being written and
# anything older is provably superseded. This never races the writer.
set -uo pipefail

JOB="${1:-lyra2_spoc}"
KEEP="${2:-1}"          # complete checkpoints to retain, besides any in flight
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="$REPO_ROOT/outputs/lyra_train/lyra_2/lyra2/$JOB/checkpoints"
LOG="$REPO_ROOT/outputs/lyra_train/prune.log"
INTERVAL="${INTERVAL:-60}"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "watching $CKPT (keep $KEEP complete, poll ${INTERVAL}s)"

while true; do
  if [ -f "$CKPT/latest_checkpoint.txt" ]; then
    LATEST=$(tr -d '[:space:]' < "$CKPT/latest_checkpoint.txt")
    if [ -n "$LATEST" ] && [ -d "$CKPT/$LATEST" ]; then
      # every complete checkpoint, oldest first, up to and including LATEST
      mapfile -t COMPLETE < <(ls -1d "$CKPT"/iter_* 2>/dev/null | sort -V | \
        awk -v last="$CKPT/$LATEST" '{print} $0==last{exit}')
      n=${#COMPLETE[@]}
      if [ "$n" -gt "$KEEP" ]; then
        for d in "${COMPLETE[@]:0:$((n - KEEP))}"; do
          sz=$(du -sh "$d" 2>/dev/null | cut -f1)
          log "pruning $(basename "$d") ($sz); latest is $LATEST"
          rm -rf "$d"
        done
        log "disk now: $(df -h "$REPO_ROOT" | tail -1 | awk '{print $4}') free"
      fi
    fi
  fi

  AVAIL=$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')
  # One checkpoint is ~96 GB; below that the next save cannot complete.
  [ "$AVAIL" -lt 110 ] && log "WARNING: only ${AVAIL}G free, one checkpoint is ~96G"
  sleep "$INTERVAL"
done
