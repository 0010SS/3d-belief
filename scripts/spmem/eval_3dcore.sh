#!/usr/bin/env bash
# Evaluate the finetuned SpMem on 3D-CORE, through the SAME entrypoint the
# published VGGT / DFoT / 3D-Belief rows use (scripts/rollouts/reasoning.sh).
#
# Fairness: SpMemReplayModel overrides only _predict_key_video_autoregressive, so
# the VGGT lift, geometry and metric code are inherited from DFoTVGGTModel
# unchanged. Running both rows from reasoning.sh with the same SEED keeps the
# episode subset and every downstream knob identical, which is the whole point
# (SPMEM.md §5).
#
# Stages: A1 generation with the finetuned transformer -> Phase B rollout ->
# metrics, for SpMem and for the DFoT-VGGT reference row.
#
# Env knobs: TASK (obj_perm|obj_comp|room_comp), CKPT, TAG, GPUS, SEED, STEPS
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

TASK="${TASK:-obj_perm}"
TAG="${TAG:-finetuned}"
CKPT="${CKPT:-$REPO_ROOT/outputs/spmem_train/spmem_spoc_ft}"
GPUS="${GPUS:-0 1 2 3}"
SEED="${SEED:-4242}"
STEPS="${STEPS:-50}"
BASELINE="${BASELINE:-1}"          # also run the DFoT-VGGT reference row
LOGDIR=logs/eval; mkdir -p "$LOGDIR"

case "$TASK" in
  obj_perm)  EPROOT=data/3d-core/object_permanence; AGENT=obj_perm; METRIC=obj_perm_metrics.py ;;
  obj_comp)  EPROOT=data/3d-core/object_completion; AGENT=obj_comp; METRIC=obj_comp_metrics.py ;;
  room_comp) EPROOT=data/3d-core/room_completion;   AGENT=room_comp; METRIC=room_comp_metrics.py ;;
  *) echo "unknown TASK=$TASK"; exit 1 ;;
esac

# obj_comp imports segment_label_with_gemini at module scope and scores
# recognition with gpt-5-mini; room_comp scores with gpt-5-mini. Without real
# keys those rows cannot be computed at all — fail loudly rather than emit
# numbers produced by a stubbed VLM.
if [ "$TASK" != "obj_perm" ]; then
  : "${GEMINI_API_KEY:?$TASK needs a real GEMINI_API_KEY (segmentation)}"
  : "${OPENAI_API_KEY:?$TASK needs a real OPENAI_API_KEY (gpt-5-mini recognition)}"
fi

echo "=================================================================="
echo " 3D-CORE eval   task=$TASK  tag=$TAG  seed=$SEED"
echo " checkpoint: $CKPT"
echo "=================================================================="

# ---- 0. inputs must exist (Phase A0) ---------------------------------------
NIN=$(find "outputs/spmem_inputs/$TASK" -name "step_*.npz" 2>/dev/null | wc -l)
if [ "$NIN" -eq 0 ]; then
  echo "[A0] exporting $TASK inputs ..."
  SEED=$SEED scripts/spmem/py3db scripts/spmem/export_spmem_inputs.py \
    --task "$TASK" --out outputs/spmem_inputs \
    --episode-sample-seed "$SEED" 2>&1 | tail -3
  NIN=$(find "outputs/spmem_inputs/$TASK" -name "step_*.npz" | wc -l)
fi
echo "[A0] $NIN exported steps"

# ---- 1. generation with the finetuned model --------------------------------
if [ ! -f "$CKPT/transformer/config.json" ]; then
  echo "[A1] FATAL: no finetuned transformer at $CKPT/transformer"; exit 1
fi
echo "[A1] generating ($STEPS denoise steps) ..."
GPUS="$GPUS" TASK="$TASK" TAG="$TAG" CKPT="$CKPT" STEPS="$STEPS" \
  bash scripts/spmem/generate_parallel.sh 2>&1 | tail -6
NGEN=$(find "outputs/spmem_gen/$TAG/$TASK" -name "keyframe_7.png" 2>/dev/null | wc -l)
echo "[A1] $NGEN / $NIN steps generated"
[ "$NGEN" -eq 0 ] && { echo "[A1] FATAL: nothing generated"; exit 1; }

# ---- 2. Phase B rollout + metrics, per model -------------------------------
run_row() {                       # $1 = agent key, $2 = extra hydra args
  local key="$1"; shift
  local save="outputs/eval/$TAG/${TASK}_${key}"
  echo; echo "########## rollout: $key ##########"
  SEED="$SEED" WM_BASELINES_SAVE_PATH="$REPO_ROOT/$save" \
    bash scripts/rollouts/reasoning.sh "${AGENT}_${key}" "$@" \
    2>&1 | tail -8 | tee -a "$LOGDIR/${TAG}_${key}.log"
  echo "--- metrics: $key ---"
  scripts/spmem/py3db "scripts/calculate_metrics/$METRIC" "$save" \
    --outdir "$save/_analysis" 2>&1 | tail -12 | tee -a "$LOGDIR/${TAG}_${key}.log"
}

run_row spmem_vggt \
  "agent.world_model.spmem_cache_dir=outputs/spmem_gen/$TAG/$TASK" \
  "agent.world_model.spmem_inputs_dir=outputs/spmem_inputs/$TASK"

[ "$BASELINE" = "1" ] && run_row dfot_vggt

echo
echo "=================== SUMMARY ($TASK, seed $SEED) ==================="
for key in spmem_vggt dfot_vggt; do
  f="outputs/eval/$TAG/${TASK}_${key}/_analysis/global_stats_over_episodes.json"
  [ -f "$f" ] && { echo "--- $key ---"; cat "$f"; echo; }
done
echo "==================================================================="
