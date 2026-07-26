#!/bin/bash
#SBATCH --job-name=spmem_eval
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/eval_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/eval_%j.err

# Phase B: replay cached SpMem generations through the UNMODIFIED 3D-CORE
# rollout + metric path, then aggregate with the repo's own metric script.
#
# MODEL=spmem_vggt runs the replay model; MODEL=dfot_vggt runs the reference row
# on exactly the same episodes/seed so the two are directly comparable.
#
# Requires real GEMINI_API_KEY (Gemini-2.5-Flash segmentation) and
# OPENAI_API_KEY (gpt-5-mini recognition score) — the metric path calls both.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
cd $R

MODEL="${MODEL:-spmem_vggt}"          # spmem_vggt | dfot_vggt
TASK="${TASK:-obj_completion}"        # obj_completion | room_completion | obj_permanence
TAG="${TAG:-zeroshot}"
SEED="${SEED:-4242}"                  # RESULTS.md value, not the script default of 42

if [ -z "${GEMINI_API_KEY:-}" ] || [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "ERROR: GEMINI_API_KEY and OPENAI_API_KEY must be exported."
  echo "  The 3D-CORE metric path calls Gemini-2.5-Flash for target segmentation"
  echo "  and gpt-5-mini for the recognition score; without them no obj_comp"
  echo "  metric can be produced for ANY model, SpMem or baseline."
  exit 1
fi

case "$TASK" in
  obj_completion)  SUB=obj_comp;   EPROOT=data/3d-core/object_completion ;;
  room_completion) SUB=room_comp;  EPROOT=data/3d-core/room_completion ;;
  obj_permanence)  SUB=obj_perm;   EPROOT=data/3d-core/object_permanence ;;
  *) echo "unknown TASK=$TASK"; exit 1 ;;
esac

SCRIPT="wm_baselines/workspace/${SUB}/spoc_${TASK}_${MODEL}_workspace.py"
SAVE="outputs/eval/${TAG}/${TASK}_${MODEL}"
mkdir -p "$SAVE"

EXTRA=()
if [ "$MODEL" = "spmem_vggt" ]; then
  EXTRA+=("agent.world_model.spmem_cache_dir=outputs/spmem_gen/${TAG}/${SUB}")
  EXTRA+=("agent.world_model.spmem_inputs_dir=outputs/spmem_inputs/${SUB}")
fi

echo "=== model=$MODEL task=$TASK tag=$TAG seed=$SEED ==="
echo "    script=$SCRIPT"
echo "    save=$SAVE"

HYDRA_FULL_ERROR=1 OC_CAUSE=1 scripts/spmem/py3db "$SCRIPT" \
  +seed=$SEED \
  embodied_task.trajectory.save_path="$SAVE" \
  embodied_task.episode_root="$EPROOT" \
  "${EXTRA[@]}"
echo "[eval] rollout rc=$?"

# Aggregate with the repo's own script — including its >0.3 last-step episode
# filter — so SpMem and the baseline are summarised identically.
case "$SUB" in
  obj_comp)  MET=scripts/calculate_metrics/obj_comp_metrics.py ;;
  room_comp) MET=scripts/calculate_metrics/room_comp_metrics.py ;;
  obj_perm)  MET=scripts/calculate_metrics/obj_perm_metrics.py ;;
esac
scripts/spmem/py3db "$MET" "$SAVE" --outdir "$SAVE/_analysis"
echo "[eval] metrics rc=$?"
ls "$SAVE/_analysis" 2>/dev/null | head
