#!/bin/bash
#SBATCH --job-name=spmem_train
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/train_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/train_%j.err

# Adapt SpMem to SPOC.
#
# Only the spatial-memory / reference branch is trained
# (--trainable_modules ...), matching SpMem's own recipe: the CogVideoX backbone
# stays frozen, so what adapts is exactly the machinery that consumes the
# rendered 3D memory.
#
# Env knobs:
#   RUN_NAME     output subdir              (default spmem_overfit)
#   CLIPS_CFG    dir with videos.txt etc.   (default clips_overfit_config)
#   MAX_STEPS    training steps             (default 400)
#   CKPT_STEPS   checkpoint interval        (default 100)
#   LR           learning rate              (default 1e-5)
#   NGPU         processes                  (default 4)
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
S=$R/third_party/spmem
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem

RUN_NAME="${RUN_NAME:-spmem_overfit}"
CLIPS_CFG="${CLIPS_CFG:-$R/outputs/spmem_train/clips_overfit_config}"
MAX_STEPS="${MAX_STEPS:-400}"
CKPT_STEPS="${CKPT_STEPS:-100}"
LR="${LR:-1e-5}"
NGPU="${NGPU:-4}"

export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVP}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$R/third_party/hf_cache
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0
export PYTHONUNBUFFERED=1

cd $S

ACC_CFG=$R/slurm/accelerate_${NGPU}gpu.yaml
if [ "$NGPU" -eq 1 ]; then
  # Single GPU: plain accelerate, no DeepSpeed (which isn't installed in the
  # spmem env and is unnecessary for one process). gradient_checkpointing in the
  # trainer keeps memory in check.
  cat > "$ACC_CFG" <<YAML
compute_environment: LOCAL_MACHINE
distributed_type: NO
gpu_ids: all
num_processes: 1
mixed_precision: bf16
machine_rank: 0
num_machines: 1
main_training_function: main
use_cpu: false
YAML
else
  cat > "$ACC_CFG" <<YAML
compute_environment: LOCAL_MACHINE
gpu_ids: all
num_processes: ${NGPU}
debug: false
deepspeed_config:
  deepspeed_config_file: ${S}/accelerate_configs/zero2.yaml
  zero3_init_flag: false
distributed_type: DEEPSPEED
downcast_bf16: 'no'
enable_cpu_affinity: false
machine_rank: 0
main_training_function: main
num_machines: 1
rdzv_backend: static
same_network: true
use_cpu: false
YAML
fi

OUT=$R/outputs/spmem_train/$RUN_NAME
mkdir -p "$OUT"

echo "=== run=$RUN_NAME steps=$MAX_STEPS gpus=$NGPU clips_cfg=$CLIPS_CFG ==="
wc -l "$CLIPS_CFG"/videos.txt

$ENVP/bin/accelerate launch --config_file "$ACC_CFG" \
  training/cogvideox_image_to_video_sft_ref.py \
  --pretrained_model_name_or_path $S/ckpt/spmem_ckpt \
  --trainable_modules transformer_blocks_copy initial_combine_linear combine_linears perceiver_cross_attention ref_patch_embed \
  --is_train_cross \
  --cross_attn_interval 14 \
  --num_tracking_blocks 18 \
  --data_root $R/outputs/spmem_train \
  --caption_column "$CLIPS_CFG/prompts.txt" \
  --video_column "$CLIPS_CFG/videos.txt" \
  --tracking_column "$CLIPS_CFG/trackings.txt" \
  --cond_frames 5 \
  --ref_frames 10 \
  --height_buckets 480 \
  --width_buckets 720 \
  --frame_buckets 49 \
  --max_num_frames 49 \
  --dataloader_num_workers 4 \
  --pin_memory \
  --seed 4242 \
  --mixed_precision bf16 \
  --output_dir "$OUT" \
  --train_batch_size 1 \
  --max_train_steps "$MAX_STEPS" \
  --checkpointing_steps "$CKPT_STEPS" \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing \
  --learning_rate "$LR" \
  --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 50 \
  --lr_num_cycles 1 \
  --enable_slicing \
  --enable_tiling \
  --optimizer adamw \
  --beta1 0.9 --beta2 0.95 \
  --weight_decay 0.001 \
  --noised_image_dropout 0.05 \
  --max_grad_norm 1.0 \
  --allow_tf32 \
  --report_to wandb \
  --nccl_timeout 18000

echo "[train] exit=$? run=$RUN_NAME"
ls -la "$OUT" | head -20
