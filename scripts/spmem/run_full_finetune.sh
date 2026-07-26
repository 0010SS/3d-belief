#!/usr/bin/env bash
# Unattended: finish the corpus render -> reclaim disk -> full SpMem SPOC finetune.
#
# Sequenced because each stage needs the previous one's disk back: the clip .npz
# (54 GB) can only be deleted once render_spoc_clips.py has written the column
# files (it enumerates clips by globbing *.npz), and the finetune needs headroom
# for a 70 GB rolling checkpoint plus the ~25 GB final pipeline save.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

STEPS="${STEPS:-8000}"
CFG=outputs/spmem_train/clips_rendered_config

echo "=================================================================="
echo " UNATTENDED RUN  $(date)"
echo "=================================================================="

# ---- 1. wait for the render (columns must cover the whole corpus) -----------
NPZ=$(ls outputs/spmem_train/clips_spoc_train/*.npz 2>/dev/null | wc -l)
echo "[1/3] waiting for render columns to cover $NPZ clips ..."
for i in $(seq 1 480); do          # up to 8 h
  if [ -s "$CFG/videos.txt" ] && [ "$(wc -l < "$CFG/videos.txt")" -ge "$NPZ" ]; then break; fi
  sleep 60
done
NCOL=$(wc -l < "$CFG/videos.txt" 2>/dev/null || echo 0)
echo "[1/3] columns cover $NCOL / $NPZ clips"
if [ "$NCOL" -lt 100 ]; then
  echo "[1/3] FATAL: render did not produce a usable corpus"; exit 1
fi

# ---- 2. reclaim disk -------------------------------------------------------
echo "[2/3] disk before cleanup: $(df -h / | tail -1 | awk '{print $4}')"
bash scripts/spmem/cleanup_disk.sh --yes
echo "[2/3] disk after cleanup:  $(df -h / | tail -1 | awk '{print $4}')"

# ---- 3. full finetune ------------------------------------------------------
echo "[3/3] launching full finetune ($STEPS steps) $(date)"
NGPU=4 GPU_IDS="0,1,2,3" GRAD_ACCUM=1 STEPS="$STEPS" \
  CKPT_STEPS=1000 CKPT_LIMIT=1 VAL_EVERY=0 LR=1e-5 \
  DATA_CFG="$REPO_ROOT/$CFG" \
  OUT="$REPO_ROOT/outputs/spmem_train/spmem_spoc_ft" \
  RESUME=latest \
  bash scripts/spmem/train_spmem_spoc.sh
echo "[3/3] finetune exited rc=$? $(date)"
