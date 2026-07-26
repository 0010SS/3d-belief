#!/bin/bash
#SBATCH --job-name=render_clips
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --exclude=l06
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/render_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/render_%j.err

# Adaptation stage 2: turn the .npz clips into SpMem's mp4 training format
# (Vid.mp4 + Vid_masktarget.mp4 + prompt.txt) and emit the column files.
#
# CLIPS   : dir of .npz clips        (default clips_overfit)
# OUT     : rendered clip dir        (default <CLIPS>_rendered)
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVP}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
cd $R

CLIPS="${CLIPS:-outputs/spmem_train/clips_overfit}"
OUT="${OUT:-${CLIPS}_rendered}"

echo "=== render $(basename $CLIPS) on $(hostname) ==="
$ENVP/bin/python scripts/spmem/render_spoc_clips.py \
  --clips "$CLIPS" --out "$OUT"
echo "[render] rc=$?"
ls "${OUT}_config" 2>/dev/null
head -2 "${OUT}_config/videos.txt" 2>/dev/null
