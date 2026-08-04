#!/usr/bin/env bash
# Phase A1 — generate obj_comp keyframes with the SPOC-adapted Lyra-2, sharded
# across GPUs.
#
#   bash scripts/lyra/run_generation_sharded.sh [tag] [gpu,gpu,...]
#
# Resume is free: `generate` skips any step whose keyframe_0.png already exists
# (run_lyra_generation.py:215), so a killed shard simply picks up where it
# stopped. That matters here because a collaborator can take a GPU at any time
# and the sweep is ~4.4 h wall-clock.
#
# Measured on this node, iter_000001750 + DMD: 39.6 s sampling, 61 s end-to-end
# per step (model load ~95 s once per process, amortised over the shard).
set -uo pipefail

TAG="${1:-adapted1750}"
GPUS="${2:-4,5,6,7}"
TASK="${TASK:-obj_comp}"
ATTEMPTS="${ATTEMPTS:-30}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
source scripts/lyra/node_env.sh
PY="$CONDA_PREFIX/bin/python"
export HF_HOME="$REPO_ROOT/third_party/hf_cache" HF_HUB_OFFLINE=1

CKPT="${CKPT:-$REPO_ROOT/outputs/lyra_train/lyra_2/lyra2/lyra2_spoc/checkpoints/iter_000001750}"
INPUTS="$REPO_ROOT/outputs/lyra_inputs/$TASK"
STAGE_ROOT="$REPO_ROOT/outputs/lyra_stage/$TASK"
OUT="$REPO_ROOT/outputs/lyra_gen/$TAG/$TASK"
LOGD="$REPO_ROOT/outputs/lyra_train"
mkdir -p "$OUT" "$LOGD"

[ -d "$CKPT/model" ] || { echo "FATAL: no model dir at $CKPT/model"; exit 1; }

IFS=',' read -ra GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}
TOTAL=$(find "$INPUTS" -name trajectory.npz | wc -l)
echo "[gen] tag=$TAG task=$TASK ckpt=$(basename "$CKPT") steps=$TOTAL shards=$N gpus=$GPUS"

# Stage once per shard. Staging is pure file layout (no model), so it is cheap
# and idempotent; redoing it on resume costs seconds.
for i in $(seq 0 $((N - 1))); do
  if [ ! -d "$STAGE_ROOT/shard_$i" ]; then
    "$PY" scripts/lyra/run_lyra_generation.py stage \
      --inputs "$INPUTS" --staging "$STAGE_ROOT/shard_$i" \
      --shard "$i" --num-shards "$N" 2>&1 | tail -2
  fi
done

for i in $(seq 0 $((N - 1))); do
  GPU=${GPU_ARR[$i]}
  (
    for a in $(seq 1 "$ATTEMPTS"); do
      DONE=$(find "$OUT" -name keyframe_0.png 2>/dev/null | wc -l)
      echo "[shard $i] attempt $a on GPU $GPU ($DONE/$TOTAL steps done overall)"
      CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/lyra/run_lyra_generation.py generate \
        --staging "$STAGE_ROOT/shard_$i" --out "$OUT" \
        --checkpoint_dir "$CKPT" --use-dmd --seed 4242 \
        && { echo "[shard $i] COMPLETE"; break; }
      echo "[shard $i] exited nonzero; retrying in 60s"
      sleep 60
    done
  ) > "$LOGD/gen_shard$i.log" 2>&1 &
  echo "  shard $i -> GPU $GPU (pid $!)"
  sleep 5
done
echo "[gen] all shards launched; watch $LOGD/gen_shard*.log"
