#!/bin/bash
#SBATCH --job-name=clips_overfit
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/clips_overfit_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/clips_overfit_%j.err
set -uo pipefail
cd /weka/scratch/tshu2/zwen19/3d-belief
scripts/spmem/py3db scripts/spmem/build_spoc_clips.py --trajectories house_000298_episode_0 --stride 4 --out outputs/spmem_train/clips_overfit
echo "[clips_overfit] DONE rc=$?"
