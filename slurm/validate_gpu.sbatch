#!/bin/bash
#SBATCH --job-name=validate_gpu
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --exclude=l06
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/validate_gpu_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/validate_gpu_%j.err

# Convention gate on a GPU. pytorch3d rasterises unbinned (CPU is O(H*W*P)).
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVP}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
cd $R
echo "node=$(hostname)"
python3 -c "import torch" 2>/dev/null
NPZ=$(find outputs/spmem_inputs/obj_comp -name "step_000.npz" | head -1)
echo "using $NPZ"
$ENVP/bin/python scripts/spmem/validate_conventions.py --npz "$NPZ" --out outputs/spmem_validation
echo "[validate_gpu] rc=$?"
