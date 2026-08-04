#!/usr/bin/env bash
# Phase B -- score the cached Lyra-2 generations with the unmodified 3D-CORE
# rollout, sharded across GPUs and retried until every episode is complete.
#
#   bash scripts/lyra/run_eval_sharded.sh [gpus] [passes]
#   bash scripts/lyra/run_eval_sharded.sh 0,1,2,4,5,6,7 6
#
# Two things make this more than a for-loop:
#
# 1. **Retry passes.** The obj_comp metric path calls Gemini (segmentation) and
#    gpt-5-mini (recognition) per step. A transient `503 high demand` propagates
#    up to the workspace's bare `except: continue`, which abandons the whole
#    episode mid-way -- and because that handler still calls save(), the episode
#    looks finished. Each pass re-runs only the episodes that are not yet
#    complete, so an API hiccup costs one episode-retry instead of a wrong row.
#
# 2. **Truncated episodes are deleted before retry.** metrics_*.json is written
#    per step, so re-running a truncated episode would leave the old tail in
#    place if the retry died earlier than the first attempt. Removing the trace
#    first makes each attempt all-or-nothing.
#
# GPU 3 is deliberately not in the default list -- a collaborator's vLLM lives
# there. Every episode needs VGGT (~24-35 GB), so one shard per GPU.
set -uo pipefail

GPUS="${1:-0,1,2,4,5,6,7}"
PASSES="${2:-6}"
TAG="${LYRA_TAG:-adapted1750}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PY3DB="$REPO_ROOT/scripts/spmem/py3db"
TRACE="$REPO_ROOT/outputs/spoc_obj_completion_lyra2_vggt"
EXPORT="$REPO_ROOT/outputs/spmem_inputs/obj_comp"
LOGD="$REPO_ROOT/outputs/lyra_train"
mkdir -p "$LOGD"

IFS=',' read -ra GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}

for pass in $(seq 1 "$PASSES"); do
  TODO=$(PYTHONNOUSERSITE=1 "$PY3DB" scripts/lyra/eval_status.py --indices)
  if [ -z "$TODO" ]; then
    echo "[eval] pass $pass: nothing left to do"
    break
  fi
  IFS=',' read -ra TODO_ARR <<< "$TODO"
  echo "[eval] pass $pass/$PASSES: ${#TODO_ARR[@]} episodes to run across $N GPUs"

  # Drop truncated traces so each attempt is all-or-nothing (see header).
  for idx in "${TODO_ARR[@]}"; do
    for d in "$TRACE"/${idx}_*; do
      [ -d "$d" ] && rm -rf "$d"
    done
  done

  # Deal the episodes round-robin so a shard that draws several long episodes
  # does not hold up the pass.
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
      # Required: gemini-2.5-flash returns <seg_> tokens instead of a base64 PNG
      # mask, so supervision hands back an all-zero mask and every geometry
      # metric collapses to exactly 0.0. See _repair_empty_masks_from_boxes.
      # Must be set for EVERY row in a comparison or none of them.
      export WM_MASK_FROM_BOX=1
      SEED=4242 bash scripts/rollouts/reasoning.sh obj_comp_lyra2_vggt
    ) > "$LOGD/eval_p${pass}_s${i}.log" 2>&1 &
    echo "  shard $i -> GPU $GPU: $(echo "$SHARD" | tr ',' '\n' | wc -l) episodes (pid $!)"
    sleep 5
  done

  wait
  echo "[eval] pass $pass done:"
  PYTHONNOUSERSITE=1 "$PY3DB" scripts/lyra/eval_status.py | sed 's/^/    /'
done

echo "[eval] final status:"
PYTHONNOUSERSITE=1 "$PY3DB" scripts/lyra/eval_status.py | sed 's/^/    /'
