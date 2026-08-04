#!/usr/bin/env bash
# Wait for Phase A1 generation, then score the SpMem obj_comp row end to end.
#
# Follows the protocol in CLAUDE.md ("Scoring an obj_comp row"):
#   * the rollout goes through scripts/lyra/run_eval_row.sh, which wraps the
#     README entry point unchanged and adds only sharding, retry passes and
#     orphan reaping — the same harness the DFoT-VGGT and Lyra-2 rows used;
#   * segmentation is whatever object_detection.py pins
#     (gemini-robotics-er-1.6-preview + _detections_from_gemini). Do not
#     override it: a row scored with the old gemini-2.5-flash path has BEV/3D
#     IoU of exactly 0.0 and is not comparable to anything;
#   * GPUs 4-7 only — 0-2 wedge in AI2-THOR init on this node;
#   * scoring uses the stock binned aggregator, because that is what the
#     re-run baselines use.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

GEN=outputs/spmem_gen/final/obj_comp
TRACE_NAME=spoc_obj_completion_spmem_vggt
TAG="${TAG:-spmem_ft}"
GPUS="${GPUS:-4,5,6,7}"
PASSES="${PASSES:-4}"
TOTAL=$(find outputs/spmem_inputs/obj_comp -name "step_*.npz" | wc -l)
LOG=logs/eval; mkdir -p "$LOG" outputs/analysis
say() { echo "[objcomp $(date +%H:%M:%S)] $*"; }

say "waiting for generation: target $TOTAL chunks"
STALL=0; LAST=-1
for i in $(seq 1 900); do
  N=$(find "$GEN" -name "keyframe_7.png" 2>/dev/null | wc -l)
  ALIVE=$(ps -eo cmd --no-headers | grep -c "run_spmem_generation.py" || true)
  [ "$N" -ge "$TOTAL" ] && { say "generation complete: $N/$TOTAL"; break; }
  if [ "$ALIVE" -le 1 ]; then
    # generators exited early; only proceed if essentially everything is there
    say "generators exited with $N/$TOTAL chunks"
    break
  fi
  [ "$N" -eq "$LAST" ] && STALL=$((STALL+1)) || STALL=0
  LAST=$N
  [ "$STALL" -ge 60 ] && { say "STALLED at $N/$TOTAL for 60 min"; break; }
  sleep 60
done
N=$(find "$GEN" -name "keyframe_7.png" 2>/dev/null | wc -l)
say "proceeding with $N/$TOTAL generated chunks"
if [ "$N" -lt $((TOTAL / 2)) ]; then
  say "FATAL: fewer than half the chunks generated; not scoring a partial row"
  exit 1
fi

# ---- rollout -----------------------------------------------------------------
say "rollout: $PASSES passes over GPUs $GPUS"
SPMEM_GEN_DIR="$GEN" bash scripts/lyra/run_eval_row.sh \
  obj_comp_spmem_vggt "$TRACE_NAME" "$GPUS" "$PASSES" 2>&1 | tee "$LOG/row_spmem.log" | tail -25

# ---- score -------------------------------------------------------------------
say "scoring with the stock binned aggregator"
scripts/spmem/py3db scripts/calculate_metrics/obj_comp_metrics.py \
  "outputs/$TRACE_NAME" --outdir "outputs/analysis/$TAG" --bins 10 \
  2>&1 | tee "$LOG/score_spmem.log" | tail -30

say "comparison table"
scripts/spmem/py3db scripts/spmem/make_comparison_table.py \
  --run "SpMem-VGGT=outputs/analysis/$TAG" 2>&1 | tail -25

say "completeness"
scripts/spmem/py3db scripts/lyra/eval_status.py --trace "outputs/$TRACE_NAME" \
  --gen "$GEN" 2>&1 | head -8
say "DONE"
