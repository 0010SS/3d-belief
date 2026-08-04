#!/usr/bin/env bash
# Shard the Phase A0 obj_comp export across GPUs. AI2-THOR house loading (~50 s
# per episode) dominates, so a single process needs ~4 h for 232 episodes;
# three shards cut it to ~1.3 h. Each shard retries on the transient
# CreateObjectPrefab timeouts AI2-THOR throws, and --skip-existing makes every
# restart resume rather than redo.
set -uo pipefail
SHARD="$1"; GPU="$2"; LIST="$3"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO_ROOT"
LOG="outputs/lyra_train/export_shard${SHARD}.log"
for a in $(seq 1 30); do
  echo "[shard $SHARD] attempt $a on GPU $GPU, $(find outputs/spmem_inputs/obj_comp -name 'step_*.npz' | wc -l) steps total" >> "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" GEMINI_API_KEY=unused-in-phase-a0 \
    scripts/spmem/py3db scripts/spmem/export_spmem_inputs.py \
      --task obj_comp --out outputs/spmem_inputs --episode-list "$LIST" >> "$LOG" 2>&1
  [ $? -eq 0 ] && { echo "[shard $SHARD] done" >> "$LOG"; break; }
  sleep 10
done
