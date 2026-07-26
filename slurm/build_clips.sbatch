#!/bin/bash
#SBATCH --job-name=spmem_clips
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/clips_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/clips_%j.err

# Adaptation stage 1: VGGT memory cloud + relative camera path per SPOC clip.
# Contamination guard inside the script refuses any house that appears in 3D-CORE.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
cd $R

# Single-trajectory overfit set (the visual sanity gate before real training).
echo "=== overfit clips (one trajectory) ==="
scripts/spmem/py3db scripts/spmem/build_spoc_clips.py \
  --trajectories house_000298_episode_0 --stride 4 \
  --out outputs/spmem_train/clips_overfit

# Full contamination-free adaptation set from the val trajectories. This is the
# stop-gap corpus; the 881GB SPOC train split replaces it once extracted.
echo "=== adaptation clips (contamination-free val houses) ==="
scripts/spmem/py3db scripts/spmem/build_spoc_clips.py \
  --stride 8 --out outputs/spmem_train/clips_val_clean

echo "[clips] DONE"
du -sh outputs/spmem_train/* 2>/dev/null
