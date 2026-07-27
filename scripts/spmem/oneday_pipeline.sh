#!/usr/bin/env bash
# One-day path to an obj_comp row: stop training at a chosen step, then generate
# and evaluate on a fixed episode subset.
#
# Budget reality (measured on this node): obj_comp is ~10 chunks/episode and
# ~120 s/chunk at 25 denoising steps, so 4 GPUs do ~120 chunks/h. Everything here
# is a deliberate reduction against SpMem's recipe and must be reported as such:
#   * training stops at STOP_STEP (recipe: 8000 at twice the batch)
#   * 25 denoising steps, not 50 (costs ~0.3 dB / 0.024 corr, measured)
#   * N_EPISODES of 232 (the published DFoT / 3D-Belief rows use all 232)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

STOP_STEP="${STOP_STEP:-3000}"
N_EPISODES="${N_EPISODES:-150}"
STEPS="${STEPS:-25}"
TAG="${TAG:-oneday}"
FT=outputs/spmem_train/spmem_spoc_ft
LOG=logs/oneday; mkdir -p "$LOG"

echo "=================================================================="
echo " ONE-DAY PIPELINE  stop@${STOP_STEP}  ${N_EPISODES} episodes  ${STEPS} denoise steps"
echo " started $(date)"
echo "=================================================================="

# ---- 1. wait for the training checkpoint at STOP_STEP ----------------------
CK="$FT/checkpoint-${STOP_STEP}"
echo "[1/4] waiting for $CK ..."
for i in $(seq 1 900); do
  [ -f "$CK/transformer/config.json" ] && break
  sleep 60
done
[ -f "$CK/transformer/config.json" ] || { echo "[1/4] FATAL: $CK never appeared"; exit 1; }
# save_pretrained writes shards after config.json; wait for the size to settle
prev=0
for i in $(seq 1 60); do
  cur=$(du -sb "$CK/transformer" 2>/dev/null | cut -f1)
  [ "$cur" = "$prev" ] && [ "${cur:-0}" -gt 1000000000 ] && break
  prev=$cur; sleep 20
done
echo "[1/4] checkpoint ready ($(du -sh "$CK/transformer" | cut -f1)) $(date)"

# ---- 2. stop training to free all four GPUs --------------------------------
echo "[2/4] stopping training ..."
ps -eo pid,cmd --no-headers | grep "cogvideox_image_to_video""_sft_ref" \
  | grep -v grep | awk '{print $1}' | xargs -r kill 2>/dev/null
sleep 30
ps -eo pid,cmd --no-headers | grep "cogvideox_image_to_video""_sft_ref" \
  | grep -v grep | awk '{print $1}' | xargs -r kill -9 2>/dev/null
sleep 20
echo "[2/4] trainers left: $(ps -eo cmd --no-headers | grep -c 'cogvideox_image_to_video''_sft_ref')"
bash scripts/spmem/cleanup_disk.sh --yes 2>&1 | tail -3

# ---- 3. generation on the fixed subset -------------------------------------
EPS=$(ls -d outputs/spmem_inputs/obj_comp/*/ 2>/dev/null | head -n "$N_EPISODES" | xargs -n1 basename)
NEP=$(echo "$EPS" | wc -w)
NCH=$(for e in $EPS; do ls outputs/spmem_inputs/obj_comp/$e/step_*.npz 2>/dev/null; done | wc -l)
echo "[3/4] generating $NCH chunks over $NEP episodes at $STEPS steps $(date)"
echo "$EPS" > "$LOG/episodes.txt"

PIDS=()
for G in 0 1 2 3; do
  SPMEM_OFFLOAD=0 CUDA_VISIBLE_DEVICES=$G \
  scripts/spmem/pyspmem scripts/spmem/run_spmem_generation.py \
    --inputs outputs/spmem_inputs/obj_comp \
    --out "outputs/spmem_gen/$TAG/obj_comp" \
    --checkpoint-path "$CK" \
    --num-inference-steps "$STEPS" --seed 4242 --caption-mode fixed \
    --episodes $EPS --shard "$G" --num-shards 4 \
    > "$LOG/gen_shard$G.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || echo "[3/4] gen pid $p nonzero"; done
NGEN=$(find "outputs/spmem_gen/$TAG/obj_comp" -name "keyframe_7.png" | wc -l)
echo "[3/4] generated $NGEN / $NCH chunks $(date)"

# ---- 4. rollout + metrics --------------------------------------------------
if [ -z "${GEMINI_API_KEY:-}" ] || [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "[4/4] BLOCKED: obj_comp needs GEMINI_API_KEY + OPENAI_API_KEY."
  echo "      Generation is cached at outputs/spmem_gen/$TAG/obj_comp — once the"
  echo "      keys are in .env, finish with:"
  echo "        TASK=obj_comp TAG=$TAG BASELINE=0 bash scripts/spmem/eval_3dcore.sh"
  exit 2
fi
IDX=$(echo "$EPS" | sed 's/_.*//' | paste -sd, -)
SEED=4242 WM_BASELINES_EPISODE_INDICES="$IDX" \
  WM_BASELINES_SAVE_PATH="$REPO_ROOT/outputs/eval/$TAG/obj_comp_spmem_vggt" \
  bash scripts/rollouts/reasoning.sh obj_comp_spmem_vggt \
    "agent.world_model.spmem_cache_dir=outputs/spmem_gen/$TAG/obj_comp" \
    "agent.world_model.spmem_inputs_dir=outputs/spmem_inputs/obj_comp" \
  2>&1 | tail -5
scripts/spmem/py3db scripts/calculate_metrics/obj_comp_metrics.py \
  "outputs/eval/$TAG/obj_comp_spmem_vggt" \
  --outdir "outputs/eval/$TAG/obj_comp_spmem_vggt/_analysis" 2>&1 | tail -20
echo "[4/4] done $(date)"
