#!/bin/bash
#SBATCH --job-name=evalpilot
#SBATCH --partition=l40s,a100,h100,nvl
#SBATCH --exclude=l06
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=160G
#SBATCH --time=00:50:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/evalpilot_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/evalpilot_%j.err
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief; cd $R
N="${N:-2}"; TAG="${TAG:-pilot_zeroshot}"; SUB=obj_perm
EPS=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -n "$N" | xargs -n1 basename)
IDX=$(echo "$EPS" | sed 's/_.*//' | paste -sd, -)
echo "=== node $(hostname)  eval idx=$IDX ==="
for MODEL in spmem_vggt dfot_vggt; do
  echo "############### eval $MODEL ###############"
  EXTRA=()
  [ "$MODEL" = spmem_vggt ] && EXTRA=(agent.world_model.spmem_cache_dir="outputs/spmem_gen/$TAG/$SUB" agent.world_model.spmem_inputs_dir="outputs/spmem_inputs/$SUB")
  WM_BASELINES_EPISODE_INDICES="$IDX" HYDRA_FULL_ERROR=1 \
  $R/scripts/spmem/py3db \
    wm_baselines/workspace/obj_perm/spoc_obj_permanence_${MODEL}_workspace.py \
    +seed=4242 \
    embodied_task.trajectory.save_path="outputs/eval/$TAG/obj_permanence_${MODEL}" \
    embodied_task.episode_root="data/3d-core/object_permanence" \
    "${EXTRA[@]}" || echo "[$MODEL] rollout rc=$?"
  $R/scripts/spmem/py3db scripts/calculate_metrics/obj_perm_metrics.py \
    "outputs/eval/$TAG/obj_permanence_${MODEL}" \
    --outdir "outputs/eval/$TAG/obj_permanence_${MODEL}/_analysis" 2>&1 | tail -12 || true
done
echo "[evalpilot] DONE"
