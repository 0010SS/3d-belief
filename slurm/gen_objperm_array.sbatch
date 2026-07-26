#!/bin/bash
#SBATCH --job-name=gen_op
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --exclude=l06
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/gen_op_%A_%a.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/gen_op_%A_%a.err
# Sharded zero-shot SpMem generation over the first NEPS obj_perm episodes.
# Submit as: sbatch --array=0-3 --export=ALL,NEPS=24,TAG=zeroshot slurm/gen_objperm_array.sbatch
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief; ENVS=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem; cd $R
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVS}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$R/third_party/hf_cache PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NEPS="${NEPS:-24}"; STEPS="${STEPS:-25}"; TAG="${TAG:-zeroshot}"; SUB=obj_perm
EPS=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -n "$NEPS" | xargs -n1 basename | paste -sd' ' -)
echo "=== $(hostname) shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} neps=$NEPS ==="
$ENVS/bin/python scripts/spmem/run_spmem_generation.py \
  --inputs outputs/spmem_inputs/$SUB --out outputs/spmem_gen/$TAG/$SUB \
  --num-inference-steps "$STEPS" --seed 4242 --caption-mode fixed --episodes $EPS \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}"
echo "[gen_op] shard done rc=$?"
