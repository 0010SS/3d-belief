#!/usr/bin/env bash
# Finetune SpMem on the SPOC adaptation corpus, using SpMem's own recipe.
#
# Recipe fidelity (train_example.sh is the reference):
#   * identical --trainable_modules set, so the CogVideoX backbone stays frozen
#     and only the spatial-memory branch adapts — SpMem's actual contribution;
#   * identical --is_train_cross / --cross_attn_interval 14 /
#     --num_tracking_blocks 18 / 49x480x720 / lr 1e-5 cosine_with_restarts;
#   * seed 4242 (SPMEM.md 10.5), not SpMem's 25.
#
# Deliberate deviation: the reference runs 8 GPUs x batch 1 x accum 1 = effective
# batch 8. This node's cards are shared, so NGPU defaults to 4 and
# GRAD_ACCUM defaults to 2, preserving effective batch 8 and therefore the
# optimiser trajectory the recipe's lr/schedule were tuned for. Change both
# together or the effective batch silently drifts.
#
# Env knobs: NGPU, GPU_IDS, GRAD_ACCUM, STEPS, DATA_CFG, OUT, LR, RESUME
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

NGPU="${NGPU:-4}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
STEPS="${STEPS:-8000}"
LR="${LR:-1e-5}"
# MEASURED: one accelerate/DeepSpeed checkpoint is large (ZeRO-2 also serialises
# optimizer state), so they cannot be kept without bound on this ~99%-full shared
# filesystem.
#
# But do NOT solve that with accelerate's own rotation. Its rotation deletes a
# checkpoint directory while ranks are still writing into it, and the run dies
# with "FileNotFoundError: diffusion_pytorch_model.safetensors.index.json". That
# killed a run at step 300 with limit=1 and again at step 750 with limit=2 — the
# limit is not the fix, the rotation is. Disabled here (huge limit); retention is
# handled out-of-band by cleanup_disk.sh (KEEP_CKPT), which only removes
# checkpoints no live run is writing.
CKPT_STEPS="${CKPT_STEPS:-1000}"
CKPT_LIMIT="${CKPT_LIMIT:-1000}"
# 0 = never validate (needs spmem_validation_flag.patch). In-loop validation
# also requires Vid_target.mp4 / Vid_source.mp4 per --validation_dir, which the
# adaptation clips do not carry; check_overfit.py is the monitoring path.
VAL_EVERY="${VAL_EVERY:-0}"
# SpMem's recipe uses gradient checkpointing. On 4x80GB with only the memory
# branch trainable there may be headroom to drop it for speed; GRAD_CKPT=0 tests
# that. Keep 1 unless a measurement says otherwise.
GRAD_CKPT="${GRAD_CKPT:-1}"
# Per-GPU micro-batch. Raising this does NOT buy throughput on its own — at
# 17,550 tokens/sample the GPUs are already compute-saturated, so batch 2 roughly
# doubles step time for half the steps. It is worth setting to 2 for a different
# reason: 4 GPUs x 2 = effective batch 8, which is what SpMem's recipe uses.
TRAIN_BS="${TRAIN_BS:-1}"
# DeepSpeed config. zero2_offload.json moves the ~21 GB AdamW state to CPU
# (1.6 TB free here), cutting ~10 GB/GPU and removing the large allocation
# spike in accelerator.prepare. On this shared node other tenants routinely
# grab tens of GB during our ~10 min model load, and that spike is what OOMed
# three launches in a row. Costs some step time; a run that survives is worth it.
ZERO_CFG="${ZERO_CFG:-accelerate_configs/zero2.yaml}"
DATA_CFG="${DATA_CFG:-$REPO_ROOT/outputs/spmem_train/clips_rendered_config}"
OUT="${OUT:-$REPO_ROOT/outputs/spmem_train/spmem_spoc_ft}"
MODEL="${MODEL:-$REPO_ROOT/third_party/spmem/ckpt/spmem_ckpt}"
# RESUME IS BROKEN under the frozen (--trainable_modules) layout: accelerator.
# load_state raises "Missing key(s) in state_dict: ref_patch_embed..., 
# perceiver_cross_attention..." because the saved ZeRO-2 partitioning does not
# match the frozen parameter set. Verified twice. Default to a fresh run; set
# RESUME=latest only if you have confirmed the checkpoint actually loads.
RESUME="${RESUME:-}"

# Refuse to start alongside another trainer. Two runs sharing --output_dir race on
# accelerate's checkpoints_total_limit rotation: one deletes a checkpoint the
# other is mid-way through writing, and a rank dies with
# "FileNotFoundError: diffusion_pytorch_model.safetensors.index.json". That
# killed a run at step 300.
RUNNING=$(ps -eo cmd --no-headers | awk '/envs\/spmem\/bin\/python/ && /cogvideox/' | wc -l)
if [ "$RUNNING" -gt 0 ]; then
  echo "[train] REFUSING: $RUNNING SpMem trainer process(es) already running."
  echo "[train] Stop them first, or they will race on $OUT and corrupt checkpoints."
  exit 1
fi

for f in videos.txt trackings.txt prompts.txt; do
  [ -s "$DATA_CFG/$f" ] || { echo "[train] missing/empty $DATA_CFG/$f — run render_clips_parallel.sh first"; exit 1; }
done
NCLIPS=$(wc -l < "$DATA_CFG/videos.txt")
EFF_BATCH=$((NGPU * TRAIN_BS * GRAD_ACCUM))
echo "=================================================================="
echo " SpMem SPOC finetune"
echo "   clips           : $NCLIPS   ($DATA_CFG)"
echo "   gpus            : $NGPU  [$GPU_IDS]"
echo "   effective batch : $EFF_BATCH  (= $NGPU gpus x bs $TRAIN_BS x accum $GRAD_ACCUM)"
echo "   steps           : $STEPS   -> $((STEPS * EFF_BATCH)) samples"
echo "                     ~$(python3 -c "print(f'{$STEPS*$EFF_BATCH/$NCLIPS:.1f}')") epochs over the corpus"
echo "   lr / seed       : $LR / 4242"
echo "   out             : $OUT"
echo "=================================================================="

mkdir -p "$OUT"
ACC_CFG="$OUT/accelerate_${NGPU}gpu.yaml"
# zero2.yaml must be referenced absolutely (see the note in SpMem's own config).
cat > "$ACC_CFG" <<YAML
compute_environment: LOCAL_MACHINE
gpu_ids: "$GPU_IDS"
num_processes: $NGPU
debug: false
deepspeed_config:
  deepspeed_config_file: $REPO_ROOT/third_party/spmem/$ZERO_CFG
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

export WANDB_MODE="${WANDB_MODE:-offline}"
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0
export NCCL_BLOCKING_WAIT=1
export HF_HUB_DOWNLOAD_TIMEOUT=30

# This node has ~1440 network interfaces (veth/bridge devices from unrelated
# tooling). Left to auto-discover, torch.distributed / NCCL enumerate all of them
# over netlink and the launcher wedges in uninterruptible D state at
# `netlink_dump` before any rank spawns — it also produced
# "[c10d] The hostname of the client socket cannot be retrieved. err=-3".
# Training is single-node, so pin everything to loopback and skip discovery.
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export MASTER_ADDR=127.0.0.1
# Distinct default port so a wedged previous run cannot block a relaunch.
PORT="${PORT:-29677}"

cd "$REPO_ROOT/third_party/spmem"
exec "$SPMEM_ENV/bin/accelerate" launch --config_file "$ACC_CFG" \
  --main_process_ip 127.0.0.1 --main_process_port "$PORT" \
  training/cogvideox_image_to_video_sft_ref.py \
  --pretrained_model_name_or_path "$MODEL" \
  --trainable_modules transformer_blocks_copy initial_combine_linear \
                      combine_linears perceiver_cross_attention ref_patch_embed \
  --is_train_cross --cross_attn_interval 14 --num_tracking_blocks 18 \
  --data_root "$REPO_ROOT/outputs/spmem_train" \
  --caption_column "$DATA_CFG/prompts.txt" \
  --video_column "$DATA_CFG/videos.txt" \
  --tracking_column "$DATA_CFG/trackings.txt" \
  --cond_frames 5 --ref_frames 10 \
  --height_buckets 480 --width_buckets 720 --frame_buckets 49 --max_num_frames 49 \
  --dataloader_num_workers 4 --pin_memory \
  --seed 4242 --mixed_precision bf16 \
  --output_dir "$OUT" \
  --train_batch_size "$TRAIN_BS" --max_train_steps "$STEPS" \
  --checkpointing_steps "$CKPT_STEPS" --checkpoints_total_limit "$CKPT_LIMIT" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  $( [ "$GRAD_CKPT" = "1" ] && echo --gradient_checkpointing ) \
  --learning_rate "$LR" --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 100 --lr_num_cycles 1 \
  --enable_slicing --enable_tiling \
  --validation_epochs "$VAL_EVERY" \
  --optimizer adamw --beta1 0.9 --beta2 0.95 \
  --weight_decay 0.001 --noised_image_dropout 0.05 --max_grad_norm 1.0 --allow_tf32 \
  --report_to wandb --nccl_timeout 18000 \
  --resume_from_checkpoint "$RESUME"
