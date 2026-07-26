#!/bin/bash
#SBATCH --job-name=spmem_gen
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/gen_%A_%a.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/gen_%A_%a.err

# Phase A1: SpMem chunk generation, sharded across an array so short backfill
# slots can be used. Each task strides through the step list by NUM_SHARDS, and
# --skip-existing makes re-runs resume rather than repeat.
#
# Env knobs:
#   TASK        obj_comp | room_comp | obj_perm   (default obj_comp)
#   CKPT        transformer dir (default: zero-shot spmem_ckpt)
#   TAG         output subdir under outputs/      (default zeroshot)
#   STEPS       diffusion steps                    (default 50)
#   EPISODES    optional space-separated episode filter
#   LIMIT       optional cap on steps per shard
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem

TASK="${TASK:-obj_comp}"
TAG="${TAG:-zeroshot}"
STEPS="${STEPS:-50}"
CKPT="${CKPT:-}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"

export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVP}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$R/third_party/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd $R
ARGS=(--inputs "outputs/spmem_inputs/$TASK"
      --out "outputs/spmem_gen/$TAG/$TASK"
      --num-inference-steps "$STEPS"
      --shard "$SHARD" --num-shards "$NUM_SHARDS"
      --seed 4242)
[ -n "$CKPT" ] && ARGS+=(--checkpoint-path "$CKPT")
[ -n "${EPISODES:-}" ] && ARGS+=(--episodes ${EPISODES})
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")

echo "=== $(hostname) task=$TASK tag=$TAG shard=$SHARD/$NUM_SHARDS steps=$STEPS ==="
$ENVP/bin/python scripts/spmem/run_spmem_generation.py "${ARGS[@]}"
echo "[gen] DONE rc=$?"
