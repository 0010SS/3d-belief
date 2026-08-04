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
QUIET_MIN="${QUIET_MIN:-30}"     # a dir touched this recently may be mid-write

# Is a final save COMPLETE? save_pretrained writes config.json first and the
# shards after, so "config.json exists" does NOT mean the save finished. Deleting
# every numbered checkpoint against a half-written final save would destroy the
# run's only recoverable state. Require: an index file, every shard it references
# present, and nothing touched in the last QUIET_MIN minutes.
final_complete() {
  local t="$1/transformer"
  [ -f "$t/config.json" ] || return 1
  local idx="$t/diffusion_pytorch_model.safetensors.index.json"
  if [ -f "$idx" ]; then
    local missing
    missing=$(python3 - "$idx" "$t" <<'PY'
import json, os, sys
idx, d = sys.argv[1], sys.argv[2]
try:
    wm = json.load(open(idx)).get("weight_map", {})
except Exception:
    print("1"); raise SystemExit
files = set(wm.values())
print(str(sum(1 for f in files if not os.path.exists(os.path.join(d, f)))))
PY
) || return 1
    [ "$missing" = "0" ] || return 1
  else
    # unsharded save must have a single weights file
    ls "$t"/*.safetensors >/dev/null 2>&1 || return 1
  fi
  # nothing written recently => the save has settled
  [ -z "$(find "$t" -newermt "-${QUIET_MIN} minutes" -print -quit 2>/dev/null)" ]
}

# Never touch a checkpoint that is still being written to.
recently_touched() {
  [ -n "$(find "$1" -newermt "-${QUIET_MIN} minutes" -print -quit 2>/dev/null)" ]
}

# Never touch checkpoints belonging to a run whose trainer is alive, except the
# provably-superseded older ones (keep newest KEEP_CKPT).
TRAINER_LIVE=$(ps -eo cmd --no-headers | awk '/envs\/spmem\/bin\/python/ && /cogvideox/' | wc -l)

for d in outputs/spmem_train/*/; do
  ls -d "$d"checkpoint-*/ >/dev/null 2>&1 || continue
  mapfile -t cks < <(ls -d "$d"checkpoint-*/ 2>/dev/null | sed 's|/$||' | sort -t- -k2 -n)
  n=${#cks[@]}

  if [ "$TRAINER_LIVE" -eq 0 ] && final_complete "$d"; then
    # run finished and its final transformer/ is verified complete
    for c in "${cks[@]}"; do
      recently_touched "$c" && { say "$c KEEP: touched <${QUIET_MIN}min ago" "$(sz $c)"; continue; }
      say "$c (final transformer/ verified complete)" "$(sz $c)"
      CANDIDATES+=("$c")
    done
  else
    keep="$KEEP_CKPT"
    [ "$TRAINER_LIVE" -gt 0 ] && keep=$((KEEP_CKPT > 2 ? KEEP_CKPT : 2))
    if [ "$n" -gt "$keep" ]; then
      for ((i=0; i<n-keep; i++)); do
        if recently_touched "${cks[$i]}"; then
          say "${cks[$i]} KEEP: touched <${QUIET_MIN}min ago" "$(sz "${cks[$i]}")"
          continue
        fi
        say "${cks[$i]} (superseded; newest $keep kept$([ "$TRAINER_LIVE" -gt 0 ] && echo ', trainer live'))" \
            "$(sz "${cks[$i]}")"
        CANDIDATES+=("${cks[$i]}")
      done
    fi
    for ((i=n-keep; i<n; i++)); do
      [ "$i" -ge 0 ] && say "${cks[$i]} KEEP: newest $keep" "$(sz "${cks[$i]}")"
    done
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
