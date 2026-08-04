#!/usr/bin/env bash
# Score ONE obj_comp row with the unmodified 3D-CORE rollout, sharded across
# GPUs and retried until every episode is complete.
#
#   bash scripts/lyra/run_eval_row.sh obj_comp_lyra2_vggt  spoc_obj_completion_lyra2_vggt  0,1,2,4,5,6,7  6
#   bash scripts/lyra/run_eval_row.sh obj_comp_dfot_vggt   spoc_obj_completion_dfot_vggt   0,1,2,4,5,6,7  6
#
# Generalised from run_eval_sharded.sh so the Lyra-2 row and the DFoT-VGGT
# reference row go through byte-identical harness code -- the whole point of the
# comparison. The only per-row inputs are the agent key and the trace directory.
#
# Two behaviours worth knowing (both explained at length in run_eval_sharded.sh
# and eval_status.py):
#   * retry passes, because a transient Gemini 503 abandons an episode mid-way
#     and the workspace's bare `except: continue` makes that look like success;
#   * truncated traces are deleted before retry, so each attempt is
#     all-or-nothing.
#
# WM_MASK_FROM_BOX=1 is exported for every row. It is mandatory here: without it
# gemini-2.5-flash's <seg_> token masks decode to all zeros and every geometry
# metric is exactly 0.0. It must be on for all rows in a comparison or none.
set -uo pipefail

AGENT="${1:?agent key, e.g. obj_comp_lyra2_vggt}"
TRACE_NAME="${2:?trace dir name under outputs/, e.g. spoc_obj_completion_lyra2_vggt}"
GPUS="${3:-0,1,2,4,5,6,7}"
PASSES="${4:-6}"
TAG="${LYRA_TAG:-adapted1750}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PY3DB="$REPO_ROOT/scripts/spmem/py3db"
TRACE="$REPO_ROOT/outputs/$TRACE_NAME"
LOGD="$REPO_ROOT/outputs/lyra_train"
mkdir -p "$LOGD"

# A live generator (DFoT) has no keyframe cache, so the generation completeness
# check must be skipped for it or every episode looks permanently ungenerated.
GENCHK=""
case "$AGENT" in
  *lyra2*|*spmem*) GENCHK="" ;;
  *)               GENCHK="--no-gen-check" ;;
esac

# eval_status.py's --gen default is the Lyra cache. A SpMem row keeps its
# generations elsewhere, and without pointing the check at them every episode
# reads as ungenerated and no work is ever scheduled. Affects bookkeeping only —
# the rollout itself still goes through reasoning.sh unchanged.
GENDIR=""
case "$AGENT" in
  *spmem*) GENDIR="--gen ${SPMEM_GEN_DIR:-outputs/spmem_gen/final/obj_comp}" ;;
esac

IFS=',' read -ra GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}
echo "[row] agent=$AGENT trace=$TRACE_NAME gpus=$GPUS passes=$PASSES genchk='${GENCHK:-on}'"

# Reap AI2-THOR renderers left behind by a previous (killed) pass. They survive
# their parent python and re-parent to init, and a pile of them starves new
# CreateHouse calls: three shards sat in THOR startup for 54 minutes without
# beginning a single episode while 11 orphans held the renderer. Nothing else on
# this node runs AI2-THOR -- the collaborator's job is vLLM -- so any
# thor-CloudRendering process whose parent is init is ours and is dead weight.
reap_orphan_thor() {
  local pids
  pids=$(ps -eo pid,ppid,cmd | grep "[t]hor-CloudRendering" | awk '$2==1{print $1}')
  if [ -n "$pids" ]; then
    echo "[row] reaping $(echo "$pids" | wc -l) orphaned AI2-THOR renderer(s)"
    for p in $pids; do kill -9 "$p" 2>/dev/null; done
    sleep 5
  fi
}

for pass in $(seq 1 "$PASSES"); do
  reap_orphan_thor
  TODO=$(PYTHONNOUSERSITE=1 "$PY3DB" scripts/lyra/eval_status.py \
            --trace "outputs/$TRACE_NAME" $GENCHK $GENDIR --indices)
  if [ -z "$TODO" ]; then
    echo "[row] pass $pass: nothing left to do"
    break
  fi
  IFS=',' read -ra TODO_ARR <<< "$TODO"
  echo "[row] pass $pass/$PASSES: ${#TODO_ARR[@]} episodes across $N GPUs"

  for idx in "${TODO_ARR[@]}"; do
    for d in "$TRACE"/${idx}_*; do
      [ -d "$d" ] && rm -rf "$d"
    done
  done

  for i in $(seq 0 $((N - 1))); do
    SHARD=""
    for j in $(seq $i $N $((${#TODO_ARR[@]} - 1))); do
      SHARD="${SHARD:+$SHARD,}${TODO_ARR[$j]}"
    done
    [ -z "$SHARD" ] && continue
    GPU=${GPU_ARR[$i]}
    (
      export WM_BASELINES_EPISODE_INDICES="$SHARD"
      export CUDA_VISIBLE_DEVICES="$GPU"
      export LYRA_TAG="$TAG"
      # No mask env-vars: the segmentation model and parser are pinned in
      # object_detection.py (gemini-robotics-er-1.6-preview +
      # _detections_from_gemini), matching the collaborator's protocol. Every
      # row must be scored with the same pinned pair.
      SEED=4242 bash scripts/rollouts/reasoning.sh "$AGENT"
    ) > "$LOGD/row_${AGENT}_p${pass}_s${i}.log" 2>&1 &
    echo "  shard $i -> GPU $GPU: $(echo "$SHARD" | tr ',' '\n' | wc -l) episodes (pid $!)"
    # Stagger generously: AI2-THOR's CreateHouse contends badly when several
    # renderers initialise at once (it times out outright during the Phase A0
    # export). 5 s was not enough -- three of seven shards wedged.
    sleep 25
  done

  wait
  echo "[row] pass $pass done:"
  PYTHONNOUSERSITE=1 "$PY3DB" scripts/lyra/eval_status.py \
     --trace "outputs/$TRACE_NAME" $GENCHK $GENDIR | sed 's/^/    /'
done

echo "[row] final status for $AGENT:"
PYTHONNOUSERSITE=1 "$PY3DB" scripts/lyra/eval_status.py \
   --trace "outputs/$TRACE_NAME" $GENCHK $GENDIR | sed 's/^/    /'
