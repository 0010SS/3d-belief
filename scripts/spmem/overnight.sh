#!/usr/bin/env bash
# Unattended: finish training -> judge convergence -> extend or evaluate.
#
# Convergence is judged from the HELD-OUT curve (outputs/spmem_convergence/
# curve.jsonl), not the training loss. The training loss is unusable for this:
# it is evaluated at a random timestep each step, and on the overfit run it ROSE
# 20% while generation quality clearly improved.
#
# Verdict rules, over the held-out points (8 unseen scenes, PSNR + corr):
#   IMPROVING  last point beats step-0 by more than the standard error  -> evaluate
#   FLAT       no movement outside the noise                            -> extend training
#   DEGRADING  clearly worse than step-0                                -> stop, report
#
# "Extend" means more optimisation steps, not more clips: the corpus is 10,196
# clips and the run only draws 3,600 samples, so this is step-limited, not
# data-limited.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

FT=outputs/spmem_train/spmem_spoc_ft
CURVE=outputs/spmem_convergence/curve.jsonl
EXTEND_STEPS="${EXTEND_STEPS:-900}"
LOG=logs/overnight; mkdir -p "$LOG"

say() { echo "[overnight $(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 1. wait
say "waiting for training to finish ..."
for i in $(seq 1 900); do
  n=$(ps -eo cmd --no-headers | grep -c 'cogvideox_image_to_video''_sft_ref' || true)
  [ "$n" -le 1 ] && break
  sleep 60
done
say "training process gone; final save present: $([ -f "$FT/transformer/config.json" ] && echo yes || echo no)"

# let the watcher score the final checkpoint
say "waiting up to 40 min for the convergence watcher to score the final point ..."
for i in $(seq 1 40); do
  grep -q '"label": "final"' "$CURVE" 2>/dev/null && break
  sleep 60
done

# ---------------------------------------------------------------- 2. verdict
VERDICT=$(scripts/spmem/py3db - "$CURVE" <<'PY'
import json, sys, math
try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
except FileNotFoundError:
    print("NOCURVE"); raise SystemExit
rows.sort(key=lambda r: r["step"])
if len(rows) < 2:
    print("NOCURVE"); raise SystemExit
base, last = rows[0], rows[-1]
# standard error of the mean for the held-out set
se = lambda r, k: r.get(k + "_std", 0.0) / max(math.sqrt(max(r.get("n_clips", 1), 1)), 1)
dp = last["psnr"] - base["psnr"]
dc = last["corr"] - base["corr"]
tp = se(base, "psnr") + se(last, "psnr")
tc = se(base, "corr") + se(last, "corr")
print(f"# base step {base['step']}: PSNR {base['psnr']:.2f} corr {base['corr']:.4f}", file=sys.stderr)
print(f"# last step {last['step']}: PSNR {last['psnr']:.2f} corr {last['corr']:.4f}", file=sys.stderr)
print(f"# delta PSNR {dp:+.2f} (tol {tp:.2f})  corr {dc:+.4f} (tol {tc:.4f})", file=sys.stderr)
if dp > tp or dc > tc:
    print("IMPROVING")
elif dp < -tp and dc < -tc:
    print("DEGRADING")
else:
    print("FLAT")
PY
) 2> "$LOG/verdict_detail.txt"
cat "$LOG/verdict_detail.txt"
say "VERDICT: $VERDICT"

# ---------------------------------------------------------------- 3. branch
case "$VERDICT" in
  FLAT|NOCURVE)
    say "not yet learning measurably -> extending training by $EXTEND_STEPS steps"
    CK=$(ls -d "$FT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
    say "resuming from ${CK:-<none>}"
    G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', ' '$2>45000{print $1}' | head -2 | paste -sd, -)
    NG=$(echo "$G" | tr ',' '\n' | grep -c .)
    if [ "$NG" -lt 1 ]; then say "no free GPUs for extension; stopping"; exit 3; fi
    say "extending on GPUs [$G] ($NG cards)"
    NGPU="$NG" GPU_IDS="$G" TRAIN_BS=1 GRAD_ACCUM=2 STEPS="$EXTEND_STEPS" \
      CKPT_STEPS=150 CKPT_LIMIT=1 VAL_EVERY=0 LR=1e-5 GRAD_CKPT=1 \
      RESUME=latest PORT=29733 ZERO_CFG="accelerate_configs/zero2_offload.json" \
      OUT="$REPO_ROOT/$FT" \
      bash scripts/spmem/train_spmem_spoc.sh > logs/train/extend.log 2>&1
    say "extension finished rc=$?"
    ;;
  DEGRADING)
    say "held-out quality is WORSE than the base model — not evaluating."
    say "this usually means lr too high or the adaptation is damaging the prior."
    exit 4
    ;;
  IMPROVING)
    say "converging -> running obj_comp evaluation on ALL 232 episodes"
    if [ ! -s .env ] && [ -z "${GEMINI_API_KEY:-}" ]; then
      say "NOTE: no .env / GEMINI_API_KEY. Generation will still run and be cached;"
      say "the rollout+metrics step will stop and can be resumed once keys exist."
    fi
    CK="$FT"
    [ -f "$CK/transformer/config.json" ] || CK=$(ls -d "$FT"/checkpoint-* | sort -t- -k2 -n | tail -1)
    G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', ' '$2>45000{print $1}' | head -4 | paste -sd' ' -)
    say "generating with $CK on GPUs [$G]"
    GPUS="$G" TASK=obj_comp TAG=final CKPT="$REPO_ROOT/$CK" STEPS=25 \
      bash scripts/spmem/generate_parallel.sh > logs/gen/final_objcomp.log 2>&1
    NG=$(find outputs/spmem_gen/final/obj_comp -name "keyframe_7.png" 2>/dev/null | wc -l)
    say "generated $NG chunks"
    if [ -s .env ] || [ -n "${GEMINI_API_KEY:-}" ]; then
      TASK=obj_comp TAG=final BASELINE=0 bash scripts/spmem/eval_3dcore.sh \
        > logs/eval/final_objcomp.log 2>&1
      say "eval done; see logs/eval/final_objcomp.log"
    fi
    ;;
esac
bash scripts/spmem/cleanup_disk.sh --yes 2>&1 | tail -3
say "OVERNIGHT DONE"
