#!/usr/bin/env bash
# Runs the ENTIRE SpMem-on-3D-CORE pipeline in ONE session on an allocated node.
# Launched via a single background `srun --jobid=<ALLOC> --overlap` so the node
# is never "logged out" (this cluster breaks srun re-entry after an interactive
# session exits). All stages run sequentially; each writes its own log.
#
# Stages:
#   1. zero-shot SpMem generation for N obj_perm episodes           (spmem env)
#   2. eval SpMem-VGGT + DFoT-VGGT on those episodes + metrics       (3d-belief env)
#   3. render overfit clips already done; overfit finetune          (spmem env)
#   4. re-eval is deferred (needs manual inspection of the overfit)
#
# Env knobs: N (episodes, default 2), STEPS (default 25), TAG.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVS=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
cd "$R"
mkdir -p logs/pipeline

N="${N:-2}"; STEPS="${STEPS:-25}"; TAG="${TAG:-zeroshot}"; SUB=obj_perm
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVS}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$R/third_party/hf_cache"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=================================================="
echo " FULL PIPELINE on $(hostname)  N=$N STEPS=$STEPS TAG=$TAG"
echo " $(date)"
echo "=================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

EPS=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -n "$N" | xargs -n1 basename)
IDX=$(echo "$EPS" | sed 's/_.*//' | paste -sd, -)
echo "episodes (idx=$IDX):"; echo "$EPS"

# ---------------------------------------------------------------- 1. GENERATION
echo; echo "########## STAGE 1: SpMem generation ##########  $(date)"
$ENVS/bin/python scripts/spmem/run_spmem_generation.py \
  --inputs outputs/spmem_inputs/$SUB --out outputs/spmem_gen/$TAG/$SUB \
  --num-inference-steps "$STEPS" --seed 4242 --caption-mode fixed \
  --episodes $(echo "$EPS" | paste -sd' ' -) --save-debug \
  2>&1 | tee logs/pipeline/1_gen.log
NGEN=$(find outputs/spmem_gen/$TAG/$SUB -name "keyframe_7.png" 2>/dev/null | wc -l)
echo "generation produced $NGEN complete episodes"
if [ "$NGEN" -eq 0 ]; then echo "!! generation produced nothing; stopping"; exit 1; fi

# ---------------------------------------------------------------- 2. EVAL BOTH
for MODEL in spmem_vggt dfot_vggt; do
  echo; echo "########## STAGE 2: eval $MODEL ##########  $(date)"
  EXTRA=""
  [ "$MODEL" = spmem_vggt ] && EXTRA="agent.world_model.spmem_cache_dir=outputs/spmem_gen/$TAG/$SUB agent.world_model.spmem_inputs_dir=outputs/spmem_inputs/$SUB"
  WM_BASELINES_EPISODE_INDICES="$IDX" HYDRA_FULL_ERROR=1 \
    scripts/spmem/py3db wm_baselines/workspace/obj_perm/spoc_obj_permanence_${MODEL}_workspace.py \
    +seed=4242 \
    embodied_task.trajectory.save_path="outputs/eval/$TAG/obj_permanence_${MODEL}" \
    embodied_task.episode_root="data/3d-core/object_permanence" $EXTRA \
    2>&1 | tee logs/pipeline/2_eval_${MODEL}.log || echo "[$MODEL] rollout rc=$?"
  scripts/spmem/py3db scripts/calculate_metrics/obj_perm_metrics.py \
    "outputs/eval/$TAG/obj_permanence_${MODEL}" \
    --outdir "outputs/eval/$TAG/obj_permanence_${MODEL}/_analysis" \
    2>&1 | tee -a logs/pipeline/2_eval_${MODEL}.log || true
done

echo; echo "########## COMPARISON SUMMARY ##########"
for MODEL in spmem_vggt dfot_vggt; do
  echo "--- $MODEL ---"
  cat "outputs/eval/$TAG/obj_permanence_${MODEL}/_analysis/global_stats.json" 2>/dev/null || echo "(no stats)"
done

# ---------------------------------------------------------------- 3. OVERFIT FT
echo; echo "########## STAGE 3: overfit finetune ##########  $(date)"
if [ -f outputs/spmem_train/clips_overfit_rendered_config/videos.txt ]; then
  ACC_CFG="$R/slurm/accelerate_1gpu_live.yaml"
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
  export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
  ( cd "$R/third_party/spmem" && \
    $ENVS/bin/accelerate launch --config_file "$ACC_CFG" \
      training/cogvideox_image_to_video_sft_ref.py \
      --pretrained_model_name_or_path "$R/third_party/spmem/ckpt/spmem_ckpt" \
      --trainable_modules transformer_blocks_copy initial_combine_linear combine_linears perceiver_cross_attention ref_patch_embed \
      --is_train_cross --cross_attn_interval 14 --num_tracking_blocks 18 \
      --data_root "$R/outputs/spmem_train" \
      --caption_column "$R/outputs/spmem_train/clips_overfit_rendered_config/prompts.txt" \
      --video_column "$R/outputs/spmem_train/clips_overfit_rendered_config/videos.txt" \
      --tracking_column "$R/outputs/spmem_train/clips_overfit_rendered_config/trackings.txt" \
      --cond_frames 5 --ref_frames 10 \
      --height_buckets 480 --width_buckets 720 --frame_buckets 49 --max_num_frames 49 \
      --dataloader_num_workers 2 --pin_memory --seed 4242 --mixed_precision bf16 \
      --output_dir "$R/outputs/spmem_train/spmem_overfit" \
      --train_batch_size 1 --max_train_steps 300 --checkpointing_steps 100 \
      --gradient_accumulation_steps 1 --gradient_checkpointing \
      --learning_rate 2e-5 --lr_scheduler cosine_with_restarts --lr_warmup_steps 50 --lr_num_cycles 1 \
      --enable_slicing --enable_tiling --optimizer adamw --beta1 0.9 --beta2 0.95 \
      --weight_decay 0.001 --noised_image_dropout 0.05 --max_grad_norm 1.0 --allow_tf32 \
      --report_to wandb --nccl_timeout 18000 ) \
    2>&1 | tee logs/pipeline/3_overfit.log || echo "[overfit] rc=$?"
else
  echo "overfit clips not rendered; skipping finetune"
fi

echo; echo "=================================================="
echo " FULL PIPELINE DONE  $(date)"
echo "=================================================="
