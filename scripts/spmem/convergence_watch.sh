#!/usr/bin/env bash
# Convergence curve for the SpMem finetune, measured on HELD-OUT scenes.
#
# Why not the training loss: it is evaluated at a random timestep each step, so
# it mostly reports which timestep got drawn. Measured on the overfit run, the
# loss ROSE 20% while generation quality clearly improved (+1.71 dB PSNR,
# corr 0.317 -> 0.582). It cannot show convergence.
#
# Instead: whenever a new checkpoint appears, generate from clips the model has
# never trained on and score them against their real future frames. Rising
# PSNR/corr that then flattens is convergence; flat from the start is not
# learning; rising-then-falling is overfitting.
#
# Env: FT (training output dir), CLIPS, GPU, STEPS (denoise steps), OUT
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

FT="${FT:-outputs/spmem_train/spmem_spoc_ft}"
CLIPS="${CLIPS:-outputs/spmem_train/clips_holdout}"
GPU="${GPU:-5}"
STEPS="${STEPS:-25}"          # 25 is enough to rank checkpoints; costs ~0.3 dB vs 50
OUT="${OUT:-outputs/spmem_convergence}"
JSONL="$OUT/curve.jsonl"
export SPMEM_OFFLOAD="${SPMEM_OFFLOAD:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"

# Other tenants on this node routinely swing a card's free memory by tens of GB
# within minutes — a fixed scoring GPU got 73 GB taken out from under it mid-run.
# Pick the emptiest allowed card at each scoring pass instead. CANDIDATES excludes
# whichever GPUs training is using.
CANDIDATES="${CANDIDATES:-1 3 4}"
NEED_MB="${NEED_MB:-30000}"

pick_gpu() {
  local best="" bestfree=0 free
  for g in $CANDIDATES; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null)
    [ -z "$free" ] && continue
    if [ "$free" -gt "$bestfree" ]; then bestfree=$free; best=$g; fi
  done
  [ -n "$best" ] && [ "$bestfree" -ge "$NEED_MB" ] && { echo "$best"; return 0; }
  return 1
}

score_ckpt() {          # $1 = checkpoint dir, $2 = label
  local ck="$1" label="$2"
  [ -f "$OUT/.done_$label" ] && return 0
  local g
  if ! g=$(pick_gpu); then
    echo "[conv] no card with >=${NEED_MB}MB free among [$CANDIDATES]; deferring $label"
    return 1          # no marker written, so it retries next pass
  fi
  echo "[conv] scoring $label on GPU $g $(date +%T)"
  local extra=()
  [ "$ck" != "BASE" ] && extra=(--checkpoint-path "$ck")
  local i=0 ok=0
  for clip in "$CLIPS"/*.npz; do
    [ -e "$clip" ] || continue
    CUDA_VISIBLE_DEVICES="$g" timeout 2400 scripts/spmem/pyspmem \
      scripts/spmem/check_overfit.py --clip "$clip" \
      --out "$OUT/$label/clip$i" --num-inference-steps "$STEPS" "${extra[@]}" \
      > "$OUT/$label.clip$i.log" 2>&1 && ok=$((ok+1))
    i=$((i+1))
  done
  if [ "$ok" -eq 0 ]; then
    echo "[conv] all clips failed for $label (see $OUT/$label.clip*.log); will retry"
    return 1
  fi
  scripts/spmem/py3db - "$OUT/$label" "$label" "$JSONL" <<'PY'
import json, sys, glob, os, numpy as np
d, label, jsonl = sys.argv[1], sys.argv[2], sys.argv[3]
ps, cs = [], []
for f in sorted(glob.glob(os.path.join(d, "clip*/scores.json"))):
    s = json.load(open(f)); ps.append(s["mean_psnr"]); cs.append(s["mean_corr"])
if ps:
    step = int(label.split("-")[-1]) if label[-1].isdigit() else 0
    rec = {"label": label, "step": step, "n_clips": len(ps),
           "psnr": float(np.mean(ps)), "psnr_std": float(np.std(ps)),
           "corr": float(np.mean(cs)), "corr_std": float(np.std(cs))}
    with open(jsonl, "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(f"[conv] {label}: PSNR {rec['psnr']:.2f}+-{rec['psnr_std']:.2f} dB   "
          f"corr {rec['corr']:.4f}+-{rec['corr_std']:.4f}  (n={len(ps)})")
PY
  touch "$OUT/.done_$label"
}

# Anchor the curve at the un-finetuned model.
score_ckpt BASE "step-0"

echo "[conv] watching $FT for new checkpoints ..."
while true; do
  for ck in "$FT"/checkpoint-*; do
    [ -d "$ck" ] || continue
    [ -f "$ck/transformer/config.json" ] || continue
    score_ckpt "$ck" "$(basename "$ck")"
  done
  # final full save, if training completed
  if [ -f "$FT/transformer/config.json" ]; then
    score_ckpt "$FT" "final"
  fi
  echo "[conv] --- curve so far ---"
  [ -s "$JSONL" ] && scripts/spmem/py3db -c "
import json,sys
rows=[json.loads(l) for l in open('$JSONL')]
rows.sort(key=lambda r: r['step'])
print(f\"  {'step':>6} {'PSNR dB':>9} {'corr':>9}  n\")
for r in rows: print(f\"  {r['step']:>6} {r['psnr']:9.2f} {r['corr']:9.4f}  {r['n_clips']}\")
"
  sleep 600
done
