#!/bin/bash
#SBATCH --job-name=gendiag_nvl
#SBATCH --partition=nvl,h100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=160G
#SBATCH --time=00:30:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/gendiag_nvl_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/gendiag_nvl_%j.err
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief; ENVS=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem; cd $R
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVS}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$R/third_party/hf_cache PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SPMEM_OFFLOAD=0    # 80GB GPU -> full pipeline on device (SpMem's native path)
SUB=obj_perm
EP=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -1 | xargs -n1 basename)
echo "=== $(hostname) NVL diag: 1 ep ($EP), 10 steps, no-offload ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$ENVS/bin/python scripts/spmem/run_spmem_generation.py \
  --inputs outputs/spmem_inputs/$SUB --out outputs/spmem_gen/diag_nvl/$SUB \
  --num-inference-steps 10 --seed 4242 --caption-mode fixed --episodes "$EP" --save-debug
echo "[gendiag_nvl] rc=$?"; find outputs/spmem_gen/diag_nvl/$SUB -name "keyframe_*.png" | wc -l
