#!/usr/bin/env bash
# Is the adaptation memorising its training scenes, or generalising?
#
# Generates the same clips under the base model and a finetuned checkpoint, for
# clips INSIDE the training corpus and clips the model has never seen. Only the
# per-clip delta is meaningful — absolute PSNR/corr vary hugely between scenes,
# so seen-vs-held-out must be compared as (finetuned - zeroshot), not directly.
#
#   seen delta >> held-out delta  -> memorising; corpus diversity is the limiter
#   seen delta ~= held-out delta  -> diversity is not the limiter
#
# Env: CKPT, GPU, N (clips per condition), STEPS
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

CKPT="${CKPT:-outputs/spmem_train/spmem_spoc_ft/checkpoint-1000}"
GPU="${GPU:-4}"
N="${N:-3}"
STEPS="${STEPS:-50}"
OUT="${OUT:-outputs/spmem_memprobe}"
export SPMEM_OFFLOAD="${SPMEM_OFFLOAD:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"

gen() {   # $1=clip  $2=tag  $3=arm(zeroshot|finetuned)
  local d="$OUT/$3/$2"
  [ -f "$d/scores.json" ] && return 0
  local extra=(); [ "$3" = finetuned ] && extra=(--checkpoint-path "$CKPT")
  CUDA_VISIBLE_DEVICES="$GPU" timeout 2400 scripts/spmem/pyspmem \
    scripts/spmem/check_overfit.py --clip "$1" --out "$d" \
    --num-inference-steps "$STEPS" "${extra[@]}" >/dev/null 2>&1
}

for cond in seen holdout; do
  i=0
  for clip in outputs/spmem_train/clips_${cond}/*.npz; do
    [ -e "$clip" ] || continue
    [ "$i" -ge "$N" ] && break
    tag="${cond}_$(basename "$clip" .npz | tail -c 30)"
    echo "[probe] $cond #$i $(basename "$clip")"
    gen "$clip" "$tag" zeroshot
    gen "$clip" "$tag" finetuned
    i=$((i+1))
  done
done

python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print(f"\n{'condition':<10} {'clip':<32} {'zs PSNR':>8} {'ft PSNR':>8} {'dPSNR':>7} "
      f"{'zs corr':>8} {'ft corr':>8} {'dcorr':>8}")
agg = {}
for tag_dir in sorted((root/"finetuned").glob("*")):
    tag = tag_dir.name
    zs, ft = root/"zeroshot"/tag/"scores.json", tag_dir/"scores.json"
    if not (zs.exists() and ft.exists()):
        continue
    a, b = json.loads(zs.read_text()), json.loads(ft.read_text())
    cond = "seen" if tag.startswith("seen") else "held-out"
    dp = b["mean_psnr"] - a["mean_psnr"]; dc = b["mean_corr"] - a["mean_corr"]
    agg.setdefault(cond, []).append((dp, dc))
    print(f"{cond:<10} {tag[-32:]:<32} {a['mean_psnr']:8.2f} {b['mean_psnr']:8.2f} "
          f"{dp:+7.2f} {a['mean_corr']:8.4f} {b['mean_corr']:8.4f} {dc:+8.4f}")
print()
for cond, v in agg.items():
    n = len(v)
    mp = sum(x[0] for x in v)/n; mc = sum(x[1] for x in v)/n
    print(f"  {cond:<10} n={n}  mean dPSNR {mp:+.2f} dB   mean dcorr {mc:+.4f}")
print("\n  seen >> held-out => memorising (diversity is the limiter)")
PY
