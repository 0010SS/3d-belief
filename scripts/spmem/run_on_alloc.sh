#!/usr/bin/env bash
# Run a stage on an existing interactive allocation via srun --overlap.
#   usage: run_on_alloc.sh <JOBID> gen|eval|both  [N] [STEPS]
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVS=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
JOBID="$1"; STAGE="${2:-both}"; N="${3:-2}"; STEPS="${4:-25}"; TAG="${TAG:-pilot_zeroshot}"; SUB=obj_perm
cd $R
EPS=$(ls -d outputs/spmem_inputs/$SUB/*/ | head -n "$N" | xargs -n1 basename)
IDX=$(echo "$EPS" | sed 's/_.*//' | paste -sd, -)
COMMON="export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3; export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:$ENVS/lib; export HF_HOME=$R/third_party/hf_cache; export PYTHONUNBUFFERED=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $R"

if [ "$STAGE" = gen ] || [ "$STAGE" = both ]; then
  echo "### GEN on $JOBID: $N eps, $STEPS steps ###"
  srun --jobid=$JOBID --overlap --gres=gpu:1 bash -lc "$COMMON; $ENVS/bin/python scripts/spmem/run_spmem_generation.py --inputs outputs/spmem_inputs/$SUB --out outputs/spmem_gen/$TAG/$SUB --num-inference-steps $STEPS --seed 4242 --caption-mode fixed --episodes $(echo "$EPS"|paste -sd' ' -) --save-debug"
fi
if [ "$STAGE" = eval ] || [ "$STAGE" = both ]; then
  for MODEL in spmem_vggt dfot_vggt; do
    echo "### EVAL $MODEL on $JOBID ###"
    EXTRA=""; [ "$MODEL" = spmem_vggt ] && EXTRA="agent.world_model.spmem_cache_dir=outputs/spmem_gen/$TAG/$SUB agent.world_model.spmem_inputs_dir=outputs/spmem_inputs/$SUB"
    srun --jobid=$JOBID --overlap --gres=gpu:1 bash -lc "cd $R; WM_BASELINES_EPISODE_INDICES=$IDX HYDRA_FULL_ERROR=1 scripts/spmem/py3db wm_baselines/workspace/obj_perm/spoc_obj_permanence_${MODEL}_workspace.py +seed=4242 embodied_task.trajectory.save_path=outputs/eval/$TAG/obj_permanence_${MODEL} embodied_task.episode_root=data/3d-core/object_permanence $EXTRA" || echo "[$MODEL] rc=$?"
    srun --jobid=$JOBID --overlap bash -lc "cd $R; scripts/spmem/py3db scripts/calculate_metrics/obj_perm_metrics.py outputs/eval/$TAG/obj_permanence_${MODEL} --outdir outputs/eval/$TAG/obj_permanence_${MODEL}/_analysis 2>&1 | tail -12"
  done
fi
echo "[run_on_alloc] $STAGE DONE"
