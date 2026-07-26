#!/usr/bin/env bash
# Phase A1: run SpMem generation over exported 3D-CORE steps, sharded across GPUs.
#
# Each worker loads its own CogVideoX-5B + T5 (~35 GB in bf16 without offload), so
# one worker per GPU and only on cards with ~80 GB free. SPMEM_OFFLOAD=0 keeps
# everything resident (fast); set 1 to fit a ~44 GB card at a large speed cost.
#
# Env knobs:
#   GPUS       space-separated GPU ids, one worker each   (default "0 1 2 3")
#   TASK       obj_perm | obj_comp | room_comp            (default obj_perm)
#   TAG        output tag under outputs/spmem_gen/         (default finetuned)
#   CKPT       finetuned transformer dir; empty = zero-shot
#   STEPS      denoising steps                             (default 50)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

GPUS="${GPUS:-0 1 2 3}"
TASK="${TASK:-obj_perm}"
TAG="${TAG:-finetuned}"
CKPT="${CKPT:-}"
STEPS="${STEPS:-50}"
CAPTION="${CAPTION:-fixed}"
INPUTS="${INPUTS:-outputs/spmem_inputs/$TASK}"
OUT="${OUT:-outputs/spmem_gen/$TAG/$TASK}"
LOGDIR="${LOGDIR:-logs/gen}"
export SPMEM_OFFLOAD="${SPMEM_OFFLOAD:-0}"
mkdir -p "$LOGDIR"

read -ra GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}
NSTEP=$(find "$INPUTS" -name "step_*.npz" 2>/dev/null | wc -l)
echo "[gen] task=$TASK tag=$TAG steps=$STEPS offload=$SPMEM_OFFLOAD"
echo "[gen] $NSTEP exported steps -> $OUT   ($N workers on GPUs [$GPUS])"
echo "[gen] checkpoint: ${CKPT:-<zero-shot: base spmem_ckpt>}"
[ "$NSTEP" -eq 0 ] && { echo "[gen] nothing to generate; run export_spmem_inputs.py"; exit 1; }

CKPT_ARG=()
[ -n "$CKPT" ] && CKPT_ARG=(--checkpoint-path "$CKPT")

PIDS=()
for ((S=0; S<N; S++)); do
  CUDA_VISIBLE_DEVICES="${GPU_ARR[$S]}" \
  scripts/spmem/pyspmem scripts/spmem/run_spmem_generation.py \
    --inputs "$INPUTS" --out "$OUT" \
    --num-inference-steps "$STEPS" --seed 4242 --caption-mode "$CAPTION" \
    "${CKPT_ARG[@]}" \
    --shard "$S" --num-shards "$N" > "$LOGDIR/gen_${TAG}_shard$S.log" 2>&1 &
  PIDS+=($!)
  echo "[gen] shard $S -> gpu ${GPU_ARR[$S]} pid $!"
done

RC=0
for p in "${PIDS[@]}"; do wait "$p" || { echo "[gen] pid $p nonzero"; RC=1; }; done
DONE=$(find "$OUT" -name "keyframe_7.png" 2>/dev/null | wc -l)
echo "[gen] done (rc=$RC): $DONE / $NSTEP steps have a full keyframe set"
exit $RC
