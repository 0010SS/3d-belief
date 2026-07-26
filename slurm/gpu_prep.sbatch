#!/bin/bash
#SBATCH --job-name=gpu_prep
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --exclude=l06
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/gpu_prep_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/gpu_prep_%j.err

# One backfill window does both GPU-dependent prep steps:
#   1. convention gate (validate_conventions.py)
#   2. render the overfit clips into SpMem training format
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVP}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
cd $R
echo "=== node $(hostname) ==="

echo "=== 1. convention gate ==="
NPZ=$(find outputs/spmem_inputs/obj_comp -name "step_000.npz" | head -1)
$ENVP/bin/python scripts/spmem/validate_conventions.py --npz "$NPZ" --out outputs/spmem_validation
echo "[gate] rc=$?"

echo "=== 2. render overfit clips ==="
$ENVP/bin/python scripts/spmem/render_spoc_clips.py \
  --clips outputs/spmem_train/clips_overfit \
  --out outputs/spmem_train/clips_overfit_rendered
echo "[render] rc=$?"
ls outputs/spmem_train/clips_overfit_rendered_config 2>/dev/null
echo "[gpu_prep] DONE"
