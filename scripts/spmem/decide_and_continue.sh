#!/usr/bin/env bash
# After a run ends: score the final model, judge convergence, and either continue
# training or hand off to evaluation.
#
# Convergence is judged on the HELD-OUT curve (8 unseen scenes), never the
# training loss — the loss is evaluated at a random timestep each step and on the
# overfit run it ROSE 20% while generation quality clearly improved.
#
# Continuation note: `accelerator.load_state` cannot resume this run —
# --trainable_modules freezes 68% of the transformer and the saved ZeRO-2
# partitioning no longer matches, so resume dies with
# "Missing key(s) in state_dict: ref_patch_embed...". Verified twice. Instead we
# start a fresh run whose --pretrained_model_name_or_path is the previous run's
# saved pipeline, so the weights carry over; optimizer moments and the LR
# schedule restart.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

FT="${FT:-outputs/spmem_train/spmem_wide_ft}"
CURVE="${CURVE:-outputs/spmem_convergence_wide/curve.jsonl}"
CONT_HOURS="${CONT_HOURS:-5}"
SEC_PER_STEP="${SEC_PER_STEP:-26}"
GPU_IDS="${GPU_IDS:-4,5,6,7}"
NGPU="${NGPU:-4}"
LOG=logs/decide; mkdir -p "$LOG"
say() { echo "[decide $(date +%H:%M:%S)] $*"; }

# ---- 1. wait for the trainer to exit -----------------------------------------
say "waiting for training to finish ..."
for i in $(seq 1 900); do
  [ "$(ps -eo cmd --no-headers | awk '/envs\/spmem\/bin\/python/ && /cogvideox/' | wc -l)" -eq 0 ] && break
  sleep 60
done
say "trainer gone. final pipeline present: $([ -f "$FT/transformer/config.json" ] && echo yes || echo NO)"

# ---- 2. let the watcher score the final point --------------------------------
say "waiting up to 60 min for the final score ..."
for i in $(seq 1 60); do
  grep -q '"label": "final"' "$CURVE" 2>/dev/null && break
  sleep 60
done

# ---- 3. verdict ---------------------------------------------------------------
VERDICT=$(scripts/spmem/py3db - "$CURVE" 2>"$LOG/verdict.txt" <<'PY'
import json, sys, math
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows.sort(key=lambda r:r["step"])
if len(rows) < 3:
    print("TOOFEW"); raise SystemExit
se = lambda r,k: r[k+"_std"]/math.sqrt(max(r["n_clips"],1))
base, last = rows[0], rows[-1]
tail = rows[-3:]
# least-squares slope over the last three points, per 1000 steps
def slope(key):
    xs=[r["step"] for r in tail]; ys=[r[key] for r in tail]
    mx=sum(xs)/len(xs); my=sum(ys)/len(ys)
    den=sum((x-mx)**2 for x in xs)
    return 0.0 if den==0 else sum((x-mx)*(y-my) for x,y in zip(xs,ys))/den*1000
sp, sc = slope("psnr"), slope("corr")
tol_p = se(last,"psnr")          # "flat" = slope smaller than one SE per 1000 steps
tol_c = se(last,"corr")
print(f"# base  step {base['step']:>5}: PSNR {base['psnr']:6.2f}  corr {base['corr']:.4f}", file=sys.stderr)
print(f"# last  step {last['step']:>5}: PSNR {last['psnr']:6.2f}  corr {last['corr']:.4f}", file=sys.stderr)
print(f"# vs base: PSNR {last['psnr']-base['psnr']:+.2f}  corr {last['corr']-base['corr']:+.4f}", file=sys.stderr)
print(f"# slope/1k steps (last 3): PSNR {sp:+.2f} (tol {tol_p:.2f})  corr {sc:+.4f} (tol {tol_c:.4f})", file=sys.stderr)
if sp > tol_p or sc > tol_c:
    print("IMPROVING")        # still climbing -> more training should help
elif sp < -tol_p and sc < -tol_c:
    print("DEGRADING")        # actively getting worse -> more training will hurt
else:
    print("FLAT")             # plateaued
PY
)
cat "$LOG/verdict.txt"
say "VERDICT: $VERDICT"

STEPS=$(python3 -c "print(int($CONT_HOURS*3600/$SEC_PER_STEP))")

case "$VERDICT" in
  IMPROVING|TOOFEW)
    say "still improving -> continuing for ~${CONT_HOURS}h ($STEPS steps) from the saved pipeline"
    if [ ! -f "$FT/transformer/config.json" ]; then
      say "FATAL: no saved pipeline at $FT to continue from"; exit 1
    fi
    CONT="$REPO_ROOT/outputs/spmem_train/spmem_wide_ft_cont"
    NGPU="$NGPU" GPU_IDS="$GPU_IDS" TRAIN_BS=1 GRAD_ACCUM=2 STEPS="$STEPS" \
      CKPT_STEPS=200 CKPT_LIMIT=1000 VAL_EVERY=0 LR=5e-6 GRAD_CKPT=1 RESUME="" \
      PORT=29781 ZERO_CFG="accelerate_configs/zero2_offload.json" \
      MODEL="$REPO_ROOT/$FT" \
      DATA_CFG="$REPO_ROOT/outputs/spmem_train/clips_wide_rendered_config" \
      OUT="$CONT" \
      bash scripts/spmem/train_spmem_spoc.sh > logs/train/wide_cont.log 2>&1
    say "continuation exited rc=$?"
    ;;
  FLAT)
    say "plateaued -> not spending more compute; the model is what it is"
    ;;
  DEGRADING)
    say "getting worse with training -> stopping. More steps would hurt."
    say "The earlier checkpoint is the better model; see $CURVE."
    ;;
esac
say "DONE"
