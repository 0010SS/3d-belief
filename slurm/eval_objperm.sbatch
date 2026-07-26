#!/bin/bash
#SBATCH --job-name=eval_op
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --exclude=l06
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/eval_op_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/eval_op_%j.err
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief; cd $R
NEPS="${NEPS:-24}"; TAG="${TAG:-zeroshot}"; SUB=obj_perm
IDX=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -n "$NEPS" | xargs -n1 basename | sed 's/_.*//' | paste -sd, -)
echo "=== $(hostname) eval idx=$IDX ==="
for MODEL in spmem_vggt dfot_vggt; do
  echo "############### $MODEL ###############"
  EXTRA=()
  [ "$MODEL" = spmem_vggt ] && EXTRA=(agent.world_model.spmem_cache_dir="outputs/spmem_gen/$TAG/$SUB" agent.world_model.spmem_inputs_dir="outputs/spmem_inputs/$SUB")
  WM_BASELINES_EPISODE_INDICES="$IDX" HYDRA_FULL_ERROR=1 $R/scripts/spmem/py3db \
    wm_baselines/workspace/obj_perm/spoc_obj_permanence_${MODEL}_workspace.py +seed=4242 \
    embodied_task.trajectory.save_path="outputs/eval/$TAG/obj_permanence_${MODEL}" \
    embodied_task.episode_root="data/3d-core/object_permanence" "${EXTRA[@]}" || echo "[$MODEL] rc=$?"
  $R/scripts/spmem/py3db scripts/calculate_metrics/obj_perm_metrics.py \
    "outputs/eval/$TAG/obj_permanence_${MODEL}" --outdir "outputs/eval/$TAG/obj_permanence_${MODEL}/_analysis" 2>&1 | tail -12 || true
done
echo "[eval_op] DONE"
