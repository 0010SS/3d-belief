#!/bin/bash
#SBATCH --job-name=validate_conv
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/validate_conv_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/validate_conv_%j.err

# Convention gate. PyTorch3D falls back to CPU when no GPU is present, so this
# correctness check does not need to wait for a GPU. Runs on the cpu partition,
# where the currently-installed pytorch3d binary was built (matching glibc).
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
cd $R
echo "node=$(hostname)"; ldd --version | head -1
# SpMem pins numpy 1.26.4; the pytorch3d build pulled 2.x back in.
$ENVP/bin/python -m pip install -q --no-cache-dir "numpy==1.26.4" 2>&1 | tail -2
NPZ=$(find outputs/spmem_inputs/obj_comp -name "step_000.npz" | head -1)
echo "using $NPZ"
$ENVP/bin/python scripts/spmem/validate_conventions.py --npz "$NPZ" --out outputs/spmem_validation
echo "[validate] rc=$?"
