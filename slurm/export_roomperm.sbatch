#!/bin/bash
#SBATCH --job-name=export_roomperm
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/export_roomperm_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/export_roomperm_%j.err
set -uo pipefail
cd /weka/scratch/tshu2/zwen19/3d-belief
scripts/spmem/py3db scripts/spmem/export_spmem_inputs.py --task room_comp --out outputs/spmem_inputs
scripts/spmem/py3db scripts/spmem/export_spmem_inputs.py --task obj_perm --out outputs/spmem_inputs
echo "[export_roomperm] DONE rc=$?"
