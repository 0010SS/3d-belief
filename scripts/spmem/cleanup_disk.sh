#!/usr/bin/env bash
# Reclaim disk from SpMem intermediates. The volume is ~99% full and shared, so
# run this after any stage that writes tens of GB.
#
#   --dry-run   show what would be freed (default)
#   --yes       actually delete
#
# What is NEVER touched: third_party/spmem/ckpt (47 GB of model weights),
# outputs/spmem_inputs (Phase A0 exports), the rendered clips, and any finetuned
# transformer.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."

DO_IT=0
[ "${1:-}" = "--yes" ] && DO_IT=1

say() { printf '  %-58s %8s\n' "$1" "$2"; }
sz() { du -sh "$1" 2>/dev/null | cut -f1; }

echo "=== disk before: $(df -h / | tail -1 | awk '{print $4}') free ==="
echo

CANDIDATES=()

# Source clips: only needed until render_spoc_clips.py has written the column
# files, which enumerate clips by globbing *.npz. Deleting earlier silently
# shrinks the training corpus, so gate on the columns existing.
CFG=outputs/spmem_train/clips_rendered_config/videos.txt
CLIPS=outputs/spmem_train/clips_spoc_train
if [ -d "$CLIPS" ]; then
  if [ -s "$CFG" ]; then
    NCOL=$(wc -l < "$CFG"); NNPZ=$(ls "$CLIPS"/*.npz 2>/dev/null | wc -l)
    if [ "$NCOL" -ge "$NNPZ" ]; then
      say "$CLIPS (columns written: $NCOL >= $NNPZ npz)" "$(sz $CLIPS)"
      CANDIDATES+=("$CLIPS")
    else
      say "$CLIPS  KEEP: columns cover $NCOL of $NNPZ" "$(sz $CLIPS)"
    fi
  else
    say "$CLIPS  KEEP: column files not written yet" "$(sz $CLIPS)"
  fi
fi

# Intermediate accelerate checkpoints. Two cases:
#  a) a final transformer/ exists -> every numbered checkpoint is redundant;
#  b) training still running      -> keep the newest KEEP_CKPT, drop older ones.
# Case (b) exists so accelerate's own checkpoints_total_limit can be set high:
# its rotation deletes a checkpoint while ranks are still writing it, which
# killed a run at step 300 with
# "FileNotFoundError: diffusion_pytorch_model.safetensors.index.json".
KEEP_CKPT="${KEEP_CKPT:-2}"
for d in outputs/spmem_train/*/; do
  if [ -f "$d/transformer/config.json" ]; then
    for c in "$d"checkpoint-*/; do
      [ -d "$c" ] || continue
      say "$c (final transformer/ exists)" "$(sz $c)"
      CANDIDATES+=("$c")
    done
  else
    # sort numerically by step, drop all but the newest KEEP_CKPT
    mapfile -t cks < <(ls -d "$d"checkpoint-*/ 2>/dev/null | sed 's|/$||' \
                        | sort -t- -k2 -n)
    n=${#cks[@]}
    if [ "$n" -gt "$KEEP_CKPT" ]; then
      for ((i=0; i<n-KEEP_CKPT; i++)); do
        say "${cks[$i]} (superseded; keeping newest $KEEP_CKPT)" "$(sz "${cks[$i]}")"
        CANDIDATES+=("${cks[$i]}")
      done
    fi
  fi
done

# Per-step debug dumps from generation (--save-debug writes 49 PNGs per step).
while IFS= read -r d; do
  [ -n "$d" ] || continue
  say "$d (generation debug frames)" "$(sz $d)"
  CANDIDATES+=("$d")
done < <(find outputs/spmem_gen -maxdepth 4 -type d -name debug 2>/dev/null)

# Failed/abandoned smoke runs.
for d in outputs/spmem_train/smoke_ft outputs/spmem_train/tst_ft \
         outputs/spmem_train/clips_smoke; do
  [ -d "$d" ] && { say "$d (smoke-test leftovers)" "$(sz $d)"; CANDIDATES+=("$d"); }
done

echo
if [ ${#CANDIDATES[@]} -eq 0 ]; then
  echo "nothing safe to reclaim right now."
  exit 0
fi

if [ "$DO_IT" = "1" ]; then
  for c in "${CANDIDATES[@]}"; do rm -rf "$c"; done
  echo "=== deleted ${#CANDIDATES[@]} paths; disk now: $(df -h / | tail -1 | awk '{print $4}') free ==="
else
  echo "DRY RUN — ${#CANDIDATES[@]} paths above would be removed. Re-run with --yes."
fi
