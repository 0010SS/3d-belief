#!/bin/bash
#SBATCH --job-name=pilot_op
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --exclude=l06
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/pilot_op_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/pilot_op_%j.err

# "Make the comparison fail first" — the smallest end-to-end 3D-CORE comparison
# that needs NO API keys.
#
# obj_perm's metric is geometric occupancy IoU + local SigLIP/LPIPS (no Gemini,
# no GPT), so this whole path runs offline. In one GPU allocation:
#   1. convention gate (abort if the renderer disagrees with the pose convention)
#   2. zero-shot SpMem generation for N obj_perm episodes
#   3. Phase B replay -> SpMem-VGGT occupancy metrics
#   4. DFoT-VGGT reference on the SAME episodes
#   5. side-by-side occupancy comparison
#
# N (default 3), STEPS (default 25) keep it inside a backfill window.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVS=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
cd $R

N="${N:-2}"
STEPS="${STEPS:-25}"
TAG="${TAG:-pilot_zeroshot}"
SUB=obj_perm
export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${ENVS}/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$R/third_party/hf_cache
export PYTHONUNBUFFERED=1
echo "=== node $(hostname)  N=$N steps=$STEPS ==="

# Shared episode subset: the first N exported obj_perm episodes, by their
# task-manager index. Map episode dir -> index via the export filename prefix.
EPS=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -n "$N" | xargs -n1 basename)
IDX=$(echo "$EPS" | sed 's/_.*//' | paste -sd, -)
echo "pilot episodes (idx=$IDX):"; echo "$EPS"

echo "############### 1. convention gate ###############"
NPZ=$(find outputs/spmem_inputs/$SUB -name "step_000.npz" | head -1)
$ENVS/bin/python scripts/spmem/validate_conventions.py --npz "$NPZ" \
    --out outputs/spmem_validation || {
  echo "CONVENTION GATE FAILED — aborting before wasting generation compute."; exit 1; }

echo "############### 2. zero-shot SpMem generation ###############"
EPNAMES=$(echo "$EPS" | paste -sd' ' -)
$ENVS/bin/python scripts/spmem/run_spmem_generation.py \
    --inputs outputs/spmem_inputs/$SUB \
    --out outputs/spmem_gen/$TAG/$SUB \
    --num-inference-steps "$STEPS" --seed 4242 \
    --caption-mode fixed \
    --episodes $EPNAMES --save-debug
echo "[gen] rc=$?"

echo "############### 3. SpMem-VGGT replay + metrics ###############"
WM_BASELINES_EPISODE_INDICES="$IDX" HYDRA_FULL_ERROR=1 \
$R/scripts/spmem/py3db \
  wm_baselines/workspace/obj_perm/spoc_obj_permanence_spmem_vggt_workspace.py \
  +seed=4242 \
  embodied_task.trajectory.save_path="outputs/eval/$TAG/obj_permanence_spmem_vggt" \
  embodied_task.episode_root="data/3d-core/object_permanence" \
  agent.world_model.spmem_cache_dir="outputs/spmem_gen/$TAG/$SUB" \
  agent.world_model.spmem_inputs_dir="outputs/spmem_inputs/$SUB" || echo "[spmem-eval] rc=$?"

echo "############### 4. DFoT-VGGT reference (same episodes) ###############"
WM_BASELINES_EPISODE_INDICES="$IDX" HYDRA_FULL_ERROR=1 \
$R/scripts/spmem/py3db \
  wm_baselines/workspace/obj_perm/spoc_obj_permanence_dfot_vggt_workspace.py \
  +seed=4242 \
  embodied_task.trajectory.save_path="outputs/eval/$TAG/obj_permanence_dfot_vggt" \
  embodied_task.episode_root="data/3d-core/object_permanence" || echo "[dfot-eval] rc=$?"

echo "############### 5. occupancy comparison ###############"
for M in spmem_vggt dfot_vggt; do
  echo "--- $M ---"
  $R/scripts/spmem/py3db scripts/calculate_metrics/obj_perm_metrics.py \
    "outputs/eval/$TAG/obj_permanence_$M" \
    --outdir "outputs/eval/$TAG/obj_permanence_${M}/_analysis" 2>&1 | tail -15 || true
done
echo "[pilot_op] DONE"
