#!/usr/bin/env bash
# Wait for the overfit finetune to save, then generate from a clip it trained on
# with BOTH the finetuned transformer and the base (zero-shot) one.
#
# The comparison only means something as a pair: if the finetuned output is no
# closer to the ground truth than the zero-shot output, the adaptation loop is
# not doing anything, however good either one looks on its own.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

FT_DIR="${FT_DIR:-outputs/spmem_train/spmem_overfit}"
CLIP="${CLIP:-$(ls outputs/spmem_train/clips_overfit/*.npz | head -1)}"
OUTROOT="${OUTROOT:-outputs/spmem_overfit_check}"
GPU="${GPU:-0}"
STEPS="${STEPS:-50}"
export SPMEM_OFFLOAD="${SPMEM_OFFLOAD:-0}"   # needs ~35 GB; runs after training frees GPUs 0-3

echo "[check] waiting for $FT_DIR/transformer ..."
for i in $(seq 1 720); do            # up to 6 h
  [ -f "$FT_DIR/transformer/config.json" ] && break
  sleep 30
done
if [ ! -f "$FT_DIR/transformer/config.json" ]; then
  echo "[check] TIMED OUT waiting for the finetuned transformer"; exit 1
fi
# save_pretrained writes shards after config.json; wait for the size to settle.
echo "[check] transformer appeared; waiting for the write to settle ..."
prev=0
for i in $(seq 1 60); do
  cur=$(du -sb "$FT_DIR/transformer" 2>/dev/null | cut -f1)
  [ "$cur" = "$prev" ] && [ "$cur" -gt 1000000000 ] && break
  prev=$cur; sleep 20
done
echo "[check] transformer is $(du -sh "$FT_DIR/transformer" | cut -f1); clip=$(basename "$CLIP")"

run() {  # $1 = label, $2... = extra args
  local label="$1"; shift
  echo "[check] === generating: $label ==="
  CUDA_VISIBLE_DEVICES="$GPU" scripts/spmem/pyspmem scripts/spmem/check_overfit.py \
    --clip "$CLIP" --out "$OUTROOT/$label" --num-inference-steps "$STEPS" \
    "$@" 2>&1 | grep -vE "pycuda|CPU mode" | tail -5
}

run zeroshot
run finetuned --checkpoint-path "$FT_DIR"

echo
echo "================= OVERFIT CHECK ================="
for L in zeroshot finetuned; do
  python3 - "$OUTROOT/$L/scores.json" "$L" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(f"  {sys.argv[2]:<10s} mean PSNR {d['mean_psnr']:6.2f} dB   mean corr {d['mean_corr']:.4f}")
except Exception as e:
    print(f"  {sys.argv[2]:<10s} (no scores: {e})")
PY
done
echo "  contact sheets (tracking | generated | GT):"
echo "    $OUTROOT/zeroshot/comparison.png"
echo "    $OUTROOT/finetuned/comparison.png"
echo "================================================"
