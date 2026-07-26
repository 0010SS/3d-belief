#!/bin/bash
#SBATCH --job-name=clips_valclean
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/clips_valclean_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/clips_valclean_%j.err
set -uo pipefail
cd /weka/scratch/tshu2/zwen19/3d-belief
scripts/spmem/py3db scripts/spmem/build_spoc_clips.py --stride 8 --out outputs/spmem_train/clips_val_clean
echo "[clips_valclean] DONE rc=$?"
