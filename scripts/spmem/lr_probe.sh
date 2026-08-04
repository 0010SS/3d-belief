#!/usr/bin/env bash
# Is the held-out decline caused by the learning rate?
#
# The recipe lr (1e-5) produced a monotone decline on 8 unseen scenes:
# base 16.29 dB -> 14.61 dB by step 600, i.e. the adaptation makes the model
# WORSE. That is the signature of too-large steps on 2.6 B trainable params at
# effective batch 4, not of data starvation. Train short runs at lower lr and
# score each on the same held-out set the main curve used.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

GPU_IDS="${GPU_IDS:-0}"
STEPS="${STEPS:-150}"
LRS="${LRS:-3e-6 1e-6}"
OUTROOT=outputs/spmem_lrprobe
mkdir -p "$OUTROOT" logs/lrprobe

for LR in $LRS; do
  TAG="lr$LR"
  OUT="$REPO_ROOT/$OUTROOT/$TAG"
  echo "[lrprobe] === $TAG : $STEPS steps ==="
  [ -f "$OUT/transformer/config.json" ] || \
  NGPU=1 GPU_IDS="$GPU_IDS" TRAIN_BS=1 GRAD_ACCUM=4 STEPS="$STEPS" \
    CKPT_STEPS=100000 CKPT_LIMIT=1000 VAL_EVERY=0 LR="$LR" GRAD_CKPT=1 \
    RESUME="" PORT=$((29800 + RANDOM % 100)) \
    ZERO_CFG="accelerate_configs/zero2_offload.json" OUT="$OUT" \
    bash scripts/spmem/train_spmem_spoc.sh > "logs/lrprobe/$TAG.log" 2>&1
  echo "[lrprobe] $TAG trained rc=$?; scoring on the held-out set"
  i=0
  for clip in outputs/spmem_train/clips_holdout/*.npz; do
    SPMEM_OFFLOAD=0 CUDA_VISIBLE_DEVICES="$GPU_IDS" timeout 2400 \
      scripts/spmem/pyspmem scripts/spmem/check_overfit.py --clip "$clip" \
      --out "$OUTROOT/scores/$TAG/clip$i" --num-inference-steps 25 \
      --checkpoint-path "$OUT" > /dev/null 2>&1
    i=$((i+1))
  done
  scripts/spmem/py3db - "$OUTROOT/scores/$TAG" "$TAG" <<'PY'
import json, sys, glob, os, numpy as np
d, tag = sys.argv[1], sys.argv[2]
ps=[]; cs=[]
for f in sorted(glob.glob(os.path.join(d,"clip*/scores.json"))):
    s=json.load(open(f)); ps.append(s["mean_psnr"]); cs.append(s["mean_corr"])
if ps:
    print(f"[lrprobe] {tag}: PSNR {np.mean(ps):.2f}+-{np.std(ps):.2f}  "
          f"corr {np.mean(cs):.4f}+-{np.std(cs):.4f}  n={len(ps)}")
    print(f"[lrprobe] reference: base 16.29 dB / 0.3016 ; lr1e-5@150 15.47 dB / 0.2941")
else:
    print(f"[lrprobe] {tag}: no scores")
PY
done
echo "[lrprobe] DONE"
