#!/usr/bin/env bash
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
export HF_HOME=$R/third_party/hf_cache
P=/home/zwen19/scratchtshu2/zwen19/miniconda3/envs/3d-belief/bin/python
cd $R
echo "[$(date +%T)] downloading SPOC re-rendered train parts (~881GB)"
$P -m huggingface_hub.commands.huggingface_cli download SCAI-JHU/3d-belief \
   --repo-type dataset --local-dir ./ \
   --include "data/all_rerendered_root_parts/*" --max-workers 8 2>&1 | tail -20
echo "[$(date +%T)] parts done:"; du -sh data/all_rerendered_root_parts
