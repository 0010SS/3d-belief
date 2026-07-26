#!/usr/bin/env bash
# Build the SpMem adaptation corpus with N sharded workers across several GPUs.
#
# Each worker holds a VGGT copy (~12 GB), so workers are packed onto whichever
# GPUs have headroom — this node's cards are shared with other jobs. Shards
# partition the *selected* trajectory list, so the union is exactly the corpus a
# single unsharded run would build.
#
# Env knobs:
#   GPUS        space-separated GPU ids, one per worker   (default "0 1 2 3")
#   OUT         clip output dir
#   EPISODES    trajectories to sample                    (default 2000)
#   MAXCLIPS    total clip budget across all shards       (default 12000)
#   STRIDE / PER_EP   clip stride, cap per trajectory
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

GPUS="${GPUS:-0 1 2 3}"
OUT="${OUT:-outputs/spmem_train/clips_spoc_train}"
TRAJ="${TRAJ:-data/all_rerendered_root/train}"
EPISODES="${EPISODES:-2000}"
MAXCLIPS="${MAXCLIPS:-12000}"
STRIDE="${STRIDE:-8}"
PER_EP="${PER_EP:-6}"
LOGDIR="${LOGDIR:-logs/clips}"
mkdir -p "$LOGDIR"

read -ra GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}
echo "[build] $N shards on GPUs: $GPUS"
echo "[build] out=$OUT episodes=$EPISODES max_clips=$MAXCLIPS stride=$STRIDE per_ep=$PER_EP"

PIDS=()
for ((S=0; S<N; S++)); do
  CUDA_VISIBLE_DEVICES="${GPU_ARR[$S]}" \
  scripts/spmem/py3db scripts/spmem/build_spoc_clips.py \
    --traj-root "$TRAJ" --out "$OUT" \
    --max-episodes "$EPISODES" --episode-seed 4242 --stride "$STRIDE" \
    --clips-per-episode "$PER_EP" --max-clips "$MAXCLIPS" \
    --shard "$S" --num-shards "$N" > "$LOGDIR/build_shard$S.log" 2>&1 &
  PIDS+=($!)
  echo "[build] shard $S -> gpu ${GPU_ARR[$S]} pid $!"
done

RC=0
for p in "${PIDS[@]}"; do
  wait "$p" || { echo "[build] pid $p exited nonzero"; RC=1; }
done
echo "[build] all shards done (rc=$RC). clips on disk: $(ls "$OUT"/*.npz 2>/dev/null | wc -l)"
du -sh "$OUT" 2>/dev/null
exit $RC
