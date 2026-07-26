#!/bin/bash
#SBATCH --job-name=train_overfit
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --exclude=l06
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/train_overfit_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/train_overfit_%j.err

# Single-scene overfit on 1 GPU (much easier to schedule than 4, and the overfit
# set is 2 clips). The visual gate the user asked for before any real finetune.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
RUN_NAME=spmem_overfit \
CLIPS_CFG=$R/outputs/spmem_train/clips_overfit_rendered_config \
MAX_STEPS=300 CKPT_STEPS=100 LR=2e-5 NGPU=1 \
bash $R/slurm/train_spmem.sbatch
