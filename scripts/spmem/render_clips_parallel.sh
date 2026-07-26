#!/usr/bin/env bash
# Render the adaptation clips (stage 2) with N sharded workers, then write the
# trainer's column files in one final unsharded pass.
#
# ~7.6 s/clip/worker after the bin_size patch (scripts/spmem/patches/
# spmem_rasterizer_binsize.patch); the cost is split between PyTorch3D
# rasterisation on the GPU and two libx264 encodes on the CPU, and one worker
# saturates ~15 cores, so worker count is bounded by CPU rather than by GPU.
#
# Env knobs: WORKERS, GPUS (round-robined over workers), CLIPS, OUT
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

WORKERS="${WORKERS:-12}"
GPUS="${GPUS:-0 1 2 3}"
CLIPS="${CLIPS:-outputs/spmem_train/clips_spoc_train}"
OUT="${OUT:-outputs/spmem_train/clips_rendered}"
LOGDIR="${LOGDIR:-logs/render}"
mkdir -p "$LOGDIR"
read -ra GPU_ARR <<< "$GPUS"

echo "[render] $WORKERS workers over GPUs [$GPUS]; clips=$CLIPS out=$OUT"
echo "[render] $(ls "$CLIPS"/*.npz 2>/dev/null | wc -l) clips on disk at start"

PIDS=()
for ((S=0; S<WORKERS; S++)); do
  G="${GPU_ARR[$((S % ${#GPU_ARR[@]}))]}"
  CUDA_VISIBLE_DEVICES="$G" \
  scripts/spmem/pyspmem scripts/spmem/render_spoc_clips.py \
    --clips "$CLIPS" --out "$OUT" \
    --shard "$S" --num-shards "$WORKERS" --no-columns \
    > "$LOGDIR/render_shard$S.log" 2>&1 &
  PIDS+=($!)
done
echo "[render] pids: ${PIDS[*]}"

RC=0
for p in "${PIDS[@]}"; do wait "$p" || { echo "[render] pid $p nonzero"; RC=1; }; done
echo "[render] shards done (rc=$RC); writing column files ..."

# Final unsharded pass: every clip is already rendered, so this only stats files
# and emits videos.txt / trackings.txt / prompts.txt covering the whole corpus.
scripts/spmem/pyspmem scripts/spmem/render_spoc_clips.py \
  --clips "$CLIPS" --out "$OUT" > "$LOGDIR/render_columns.log" 2>&1
tail -3 "$LOGDIR/render_columns.log"
echo "[render] clips rendered: $(ls -d "$OUT"/*/ 2>/dev/null | wc -l)"
du -sh "$OUT" 2>/dev/null
exit $RC
