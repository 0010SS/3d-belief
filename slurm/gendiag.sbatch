#!/bin/bash
#SBATCH --job-name=gendiag
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --exclude=l06
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=160G
#SBATCH --time=00:30:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/gendiag_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/gendiag_%j.err
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief; ENVS=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem; cd $R
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVS}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$R/third_party/hf_cache PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SUB=obj_perm
EP=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -1 | xargs -n1 basename)
echo "=== $(hostname) diag: 1 episode ($EP), 10 steps ==="
$ENVS/bin/python scripts/spmem/run_spmem_generation.py \
  --inputs outputs/spmem_inputs/$SUB --out outputs/spmem_gen/diag/$SUB \
  --num-inference-steps 10 --seed 4242 --caption-mode fixed --episodes "$EP" --save-debug
echo "[gendiag] rc=$?"; find outputs/spmem_gen/diag/$SUB -name "keyframe_*.png" | wc -l
