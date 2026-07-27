#!/usr/bin/env bash
# Phase A0 export for obj_comp, wrapped so transient AI2-THOR failures don't
# cost the whole run.
#
#   bash scripts/lyra/run_export.sh [task] [gpu]
#
# export_spmem_inputs.py defaults to --skip-existing, so every restart resumes
# from what is already on disk and progress is monotonic. AI2-THOR raises
# TimeoutError from CreateObjectPrefab when asset loading stalls (seen at
# 1043/2589 while sharing a GPU), which kills the process; the loop just starts
# it again. It also leaves orphaned thor-CloudRendering renderers parented to
# init, which hold ~1.5 GB of VRAM each, so those are reaped between attempts.
set -uo pipefail

TASK="${1:-obj_comp}"
GPU="${2:-2}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUT="outputs/spmem_inputs"
LOG="outputs/lyra_train/export_${TASK}.log"
mkdir -p "$(dirname "$LOG")"

case "$TASK" in
  obj_comp)  TOTAL=2589 ;;
  obj_perm)  TOTAL=473  ;;
  room_comp) TOTAL=163  ;;
  *)         TOTAL=0    ;;
esac

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
count() { find "$OUT/$TASK" -name "step_*.npz" 2>/dev/null | wc -l; }

reap_orphan_thor() {
  # thor renderers whose parent died (ppid 1) are ours and are holding VRAM.
  for p in $(pgrep -f "thor-CloudRendering" 2>/dev/null); do
    if [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" = "1" ]; then
      # only reap ones started recently enough to be from this script's attempts
      log "reaping orphaned thor renderer $p"
      kill "$p" 2>/dev/null
    fi
  done
}

log "export $TASK on GPU $GPU, target $TOTAL steps, starting at $(count)"

for attempt in $(seq 1 40); do
  BEFORE=$(count)
  if [ "$TOTAL" -gt 0 ] && [ "$BEFORE" -ge "$TOTAL" ]; then
    log "complete: $BEFORE/$TOTAL"; break
  fi
  log "attempt $attempt: $BEFORE/$TOTAL"

  CUDA_VISIBLE_DEVICES="$GPU" GEMINI_API_KEY=unused-in-phase-a0 \
    scripts/spmem/py3db scripts/spmem/export_spmem_inputs.py \
      --task "$TASK" --out "$OUT" >> "$LOG" 2>&1
  RC=$?
  AFTER=$(count)
  log "attempt $attempt ended rc=$RC, $BEFORE -> $AFTER steps (+$((AFTER - BEFORE)))"

  if [ "$RC" -eq 0 ] && [ "$AFTER" -ge "$TOTAL" ]; then
    log "complete: $AFTER/$TOTAL"; break
  fi
  if [ "$AFTER" -le "$BEFORE" ] && [ "$attempt" -ge 3 ]; then
    # three attempts with zero progress means it is stuck on one episode, not
    # hitting transient timeouts. Stop rather than spin.
    log "NO PROGRESS over repeated attempts — stopping. Inspect $LOG."
    exit 1
  fi
  reap_orphan_thor
  sleep 20
done

log "final: $(count)/$TOTAL steps, $(ls "$OUT/$TASK" 2>/dev/null | grep -vc manifest) episodes"
