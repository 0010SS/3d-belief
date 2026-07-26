#!/bin/bash
#SBATCH --job-name=p3d_build
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/p3d_build_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/p3d_build_%j.err

# PyTorch3D CUDA extension build. No GPU needed at build time — the target
# architectures are named explicitly via TORCH_CUDA_ARCH_LIST, so this runs on
# the cpu partition and leaves the GPU partitions free for generation.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
PY=$ENVP/bin/python

# The cpu partition has no `cuda` module, so point at the shared install
# directly. 12.6.3 matches the cu126 torch build.
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
# pytorch3d's setup.py wants CUB explicitly; CUDA 12 ships it in include/.
export CUB_HOME="$CUDA_HOME/include"
echo "CUDA_HOME=$CUDA_HOME"; nvcc --version | tail -2 || { echo "no nvcc"; exit 1; }

export FORCE_CUDA=1
export MAX_JOBS=16
# L40S sm_89, A100 sm_80, H100 sm_90 — build once, run on any partition.
export TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0"

echo "[p3d] building ..."
$PY -m pip install --no-cache-dir --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@stable"
rc=$?
echo "[p3d] pip exit=$rc"

$PY - <<'PY'
import pytorch3d
from pytorch3d.renderer import PointsRasterizer, PointsRenderer, AlphaCompositor
from pytorch3d.structures import Pointclouds
print("pytorch3d", pytorch3d.__version__, "OK")
import pytorch3d._C  # the CUDA extension
print("pytorch3d._C OK")
PY
echo "[p3d] DONE"
