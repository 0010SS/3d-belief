#!/usr/bin/env bash
# Wait for a generation sweep to finish, then immediately score it.
#
#   bash scripts/lyra/chain_gen_to_eval.sh adapted6260
#
# Generation runs ~3 h and evaluation ~1.7 h on different GPU sets; chaining them
# means the eval starts the instant the last keyframe lands instead of whenever
# someone next looks at the terminal.
#
# It refuses to start the eval unless generation is genuinely complete: a partial
# cache would make `CachedGenReplayModel` raise (strict mode) on the missing
# steps, and the retry passes would burn attempts re-running episodes that can
# never succeed.
set -uo pipefail

TAG="${1:?generation tag, e.g. adapted6260}"
EVAL_GPUS="${EVAL_GPUS:-4,5,6,7}"   # 0-2 wedge in AI2-THOR init on this node
PASSES="${PASSES:-4}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
GEN="$REPO_ROOT/outputs/lyra_gen/$TAG/obj_comp"
WANT=$(find "$REPO_ROOT/outputs/lyra_inputs/obj_comp" -name trajectory.npz | wc -l)
LOG="$REPO_ROOT/outputs/lyra_train/chain_$TAG.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "waiting for generation '$TAG' to reach $WANT steps"

while true; do
  have=$(find "$GEN" -name keyframe_0.png 2>/dev/null | wc -l)
  alive=$(ps -eo cmd | grep -c "[g]enerate --staging")
  if [ "$have" -ge "$WANT" ]; then
    log "generation complete ($have/$WANT)"
    break
  fi
  if [ "$alive" -eq 0 ]; then
    log "ERROR: generation processes exited with only $have/$WANT steps. Not starting eval."
    log "  resume with: CKPT=<ckpt> bash scripts/lyra/run_generation_sharded.sh $TAG <gpus>"
    exit 1
  fi
  sleep 120
done

log "starting eval (LYRA_TAG=$TAG, gpus=$EVAL_GPUS)"
LYRA_TAG="$TAG" bash scripts/lyra/run_eval_row.sh \
    obj_comp_lyra2_vggt spoc_obj_completion_lyra2_vggt "$EVAL_GPUS" "$PASSES" \
    >> "$LOG" 2>&1

log "eval finished; aggregating"
OUT="$REPO_ROOT/outputs/analysis/lyra2_$TAG"
rm -rf "$OUT"
PYTHONNOUSERSITE=1 "$REPO_ROOT/scripts/spmem/py3db" \
    scripts/calculate_metrics/obj_comp_metrics.py \
    "outputs/spoc_obj_completion_lyra2_vggt" --outdir "$OUT" --bins 10 >> "$LOG" 2>&1
PYTHONNOUSERSITE=1 "$REPO_ROOT/scripts/spmem/py3db" \
    scripts/spmem/make_comparison_table.py --run "Lyra2-VGGT ($TAG)=$OUT" | tee -a "$LOG"
log "done"
