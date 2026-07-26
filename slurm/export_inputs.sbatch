#!/bin/bash
#SBATCH --job-name=spmem_export
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/export_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/export_%j.err

# Phase A0: export SpMem generation inputs (VGGT memory cloud + camera path)
# for every 3D-CORE step. Cheap (VGGT is ~1s/step) and only needs to run once.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
cd $R

for TASK in obj_comp room_comp obj_perm; do
  echo "=================== $TASK ==================="
  scripts/spmem/py3db scripts/spmem/export_spmem_inputs.py \
    --task "$TASK" --out outputs/spmem_inputs
  echo "exit=$? for $TASK"
done
echo "[export] ALL DONE"
du -sh outputs/spmem_inputs/* 2>/dev/null
