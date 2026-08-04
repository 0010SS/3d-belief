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
KEEP="${2:-2}"          # retain the last TWO complete checkpoints; if the newest
                        # turns out corrupt there is still a fallback to resume from
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="$REPO_ROOT/outputs/lyra_train/lyra_2/lyra2/$JOB/checkpoints"
LOG="$REPO_ROOT/outputs/lyra_train/prune.log"
INTERVAL="${INTERVAL:-60}"
CKPT_GB="${CKPT_GB:-96}"          # measured size of one checkpoint
LOW_DISK_GB="${LOW_DISK_GB:-115}" # below this, a save cannot complete
MIN_KEEP="${MIN_KEEP:-1}"         # HARD FLOOR: never shed below this many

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

  # Low-disk mode. Target is KEEP complete checkpoints, but a save needs ~96 GB
  # *on top of* whatever is already there. When headroom falls below that, shed
  # checkpoints OLDEST-FIRST until the next save fits — never the newest, which
  # is the one worth keeping. Degrades KEEP=2 -> 1 -> 0 only as far as needed,
  # then stops; it does not blindly empty the directory.
  AVAIL=$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')
  if [ "$AVAIL" -lt "$LOW_DISK_GB" ] && pgrep -f "scripts[.]train" >/dev/null; then
    while [ "$AVAIL" -lt "$LOW_DISK_GB" ]; do
      REMAIN=$(ls -1d "$CKPT"/iter_* 2>/dev/null | wc -l)
      # HARD FLOOR. Never shed the last complete checkpoint to free space.
      # Without this the loop ran to zero: it shed iter_500, iter_750 and
      # iter_1000 in turn, each time leaving the run with NO resume point after
      # ~10 h of training. A failed save costs one save interval; no checkpoint
      # at all costs the entire run. Always prefer the failed save.
      if [ "$REMAIN" -le "$MIN_KEEP" ]; then
        log "LOW DISK: ${AVAIL}G free but only $REMAIN checkpoint(s) left — REFUSING to shed below $MIN_KEEP. The next save may fail; that is cheaper than losing the run."
        break
      fi
      OLDEST=$(ls -1d "$CKPT"/iter_* 2>/dev/null | sort -V | head -1)
      [ -z "$OLDEST" ] && break
      log "LOW DISK: ${AVAIL}G free, next save needs ~${CKPT_GB}G — shedding OLDEST $(basename "$OLDEST") ($REMAIN on disk)"
      rm -rf "$OLDEST"
      # If we just removed the checkpoint the pointer names, retarget it at the
      # newest survivor so resume still has a valid, complete target.
      if [ -f "$CKPT/latest_checkpoint.txt" ]; then
        PTR=$(tr -d '[:space:]' < "$CKPT/latest_checkpoint.txt")
        if [ ! -d "$CKPT/$PTR" ]; then
          NEWEST=$(ls -1d "$CKPT"/iter_* 2>/dev/null | sort -V | tail -1)
          if [ -n "$NEWEST" ]; then
            basename "$NEWEST" > "$CKPT/latest_checkpoint.txt"
            log "  pointer retargeted to $(basename "$NEWEST")"
          else
            rm -f "$CKPT/latest_checkpoint.txt"; log "  no checkpoints left; pointer cleared"
          fi
        fi
      fi
      AVAIL=$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')
    done
    log "disk now: ${AVAIL}G free"
  fi
  sleep "$INTERVAL"
done
