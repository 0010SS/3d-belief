#!/usr/bin/env bash
# Build a DIVERSITY-first adaptation corpus: one clip from each of many episodes,
# rather than many overlapping windows from few episodes.
#
# Rationale (SPMEM.md §10.2): training draws a fixed sample budget
# (steps x effective batch). Beyond that budget, extra clips are never read, so
# what a bigger corpus can still buy is *scene coverage*. Six windows of one
# trajectory are near-duplicates; one window each from six trajectories is not.
#
# Runs build -> render -> delete-npz in batches so peak npz stays ~12 GB instead
# of the ~85 GB a monolithic build would need. The rendered mp4 pair (~2.3 MB per
# clip) is what training actually consumes.
#
# Env: EPISODES, BATCH, GPUS_BUILD, WORKERS_RENDER, OUT_CLIPS, OUT_RENDER, MIN_FREE_GB
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
source scripts/spmem/node_env.sh

EPISODES="${EPISODES:-20000}"
BATCH="${BATCH:-2500}"
GPUS_BUILD="${GPUS_BUILD:-4}"
WORKERS_RENDER="${WORKERS_RENDER:-6}"
OUT_CLIPS="${OUT_CLIPS:-outputs/spmem_train/clips_wide}"
OUT_RENDER="${OUT_RENDER:-outputs/spmem_train/clips_wide_rendered}"
MIN_FREE_GB="${MIN_FREE_GB:-70}"
LOGDIR=logs/wide; mkdir -p "$LOGDIR"

free_gb() { df -BG / | tail -1 | awk '{gsub("G","",$4); print $4}'; }

echo "=================================================================="
echo " WIDE CORPUS: $EPISODES episodes x 1 clip, batches of $BATCH"
echo " build GPUs [$GPUS_BUILD]  render workers $WORKERS_RENDER"
echo " free now: $(free_gb) G   (floor $MIN_FREE_GB G)"
echo "=================================================================="

DONE=0
while [ "$DONE" -lt "$EPISODES" ]; do
  F=$(free_gb)
  if [ "$F" -lt "$MIN_FREE_GB" ]; then
    echo "[wide] free ${F}G below floor ${MIN_FREE_GB}G — stopping early at $DONE episodes"
    break
  fi
  TARGET=$((DONE + BATCH))
  [ "$TARGET" -gt "$EPISODES" ] && TARGET=$EPISODES

  echo; echo "[wide] === batch -> $TARGET episodes (free ${F}G) $(date +%T) ==="
  # --max-episodes N with a fixed seed yields a stable prefix of the shuffled
  # pool, so growing N re-selects everything already built (skipped as existing)
  # plus the next slice. One clip per episode.
  GPUS="$GPUS_BUILD" OUT="$OUT_CLIPS" EPISODES="$TARGET" \
    MAXCLIPS="$TARGET" PER_EP=1 STRIDE=8 \
    bash scripts/spmem/build_clips_parallel.sh > "$LOGDIR/build_$TARGET.log" 2>&1
  echo "[wide] built: $(ls "$OUT_CLIPS"/*.npz 2>/dev/null | wc -l) npz"

  echo "[wide] rendering ..."
  WORKERS="$WORKERS_RENDER" GPUS="$GPUS_BUILD" CLIPS="$OUT_CLIPS" OUT="$OUT_RENDER" \
    bash scripts/spmem/render_clips_parallel.sh > "$LOGDIR/render_$TARGET.log" 2>&1
  # render_spoc_clips.py derives its column files from the *.npz glob, but this
  # loop deletes each npz once rendered — so its columns would list only the npz
  # still in flight and silently shrink the manifest (observed: 15,000 -> 7,614).
  # Rebuild from the rendered dirs, which are the ground truth.
  scripts/spmem/py3db scripts/spmem/rebuild_columns.py \
    --rendered "$OUT_RENDER" >> "$LOGDIR/render_$TARGET.log" 2>&1
  NR=$(ls -d "$OUT_RENDER"/*/ 2>/dev/null | wc -l)
  echo "[wide] rendered: $NR clips"

  # Drop the npz only for clips whose rendered pair exists, and only after the
  # column files have been written (they enumerate clips by globbing *.npz).
  CFG="${OUT_RENDER}_config/videos.txt"
  if [ -s "$CFG" ]; then
    K=0
    for f in "$OUT_CLIPS"/*.npz; do
      [ -e "$f" ] || continue
      id=$(basename "$f" .npz)
      if [ -f "$OUT_RENDER/$id/Vid.mp4" ] && [ -f "$OUT_RENDER/$id/Vid_masktarget.mp4" ]; then
        rm -f "$f"; K=$((K+1))
      fi
    done
    echo "[wide] reclaimed $K npz; free now $(free_gb)G"
  fi
  DONE=$TARGET
done

echo
echo "[wide] FINAL: $(ls -d "$OUT_RENDER"/*/ 2>/dev/null | wc -l) rendered clips, "\
"columns $(wc -l < "${OUT_RENDER}_config/videos.txt" 2>/dev/null || echo 0), free $(free_gb)G"
