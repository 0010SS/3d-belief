#!/usr/bin/env bash
# Download the Lyra-2.0 checkpoints into third_party/lyra/Lyra-2/checkpoints.
#
# The full repo is ~97 GB. We fetch ~83 GB of it: `recon/` (13.4 GB) is the
# 3DGS reconstruction head, and this integration reports the Lyra2-VGGT row
# only — the generated frames are lifted with the same SPOC-finetuned VGGT the
# DFoT-VGGT baseline uses, so Lyra's own reconstruction path is never called.
# Two of the three LoRAs (detail_enhancer, realism_boost) are cosmetic; only
# dmd_distillation is kept, for the 4-step sampling ablation.
#
# Pass --with-recon to fetch the reconstruction head as well (needed only if a
# native Lyra2-GS diagnostic row is added later).
#
# Implemented with curl rather than huggingface_hub. DNS on this node fails
# intermittently ("Temporary failure in name resolution" for huggingface.co,
# and the same for github.com during the MoGe install), and snapshot_download
# has no per-socket stall timeout — a wedged worker silently parks the whole
# transfer at 0 B/s indefinitely, which is exactly what happened at 17/83 GB.
# curl gives us resume (-C -), a stall abort (--speed-limit/--speed-time) and
# bounded retries, so progress is monotonic across failures.
set -uo pipefail

WITH_RECON=0
[ "${1:-}" = "--with-recon" ] && WITH_RECON=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/third_party/lyra/Lyra-2/checkpoints"
REPO="nvidia/Lyra-2.0"
BASE="https://huggingface.co/$REPO/resolve/main"
PARALLEL="${PARALLEL:-4}"

CONDA_BASE="$(conda info --base)"
PY="$CONDA_BASE/envs/3d-belief/bin/python"   # listing only; needs no CUDA

AVAIL_GB=$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')
NEED_GB=$(( WITH_RECON == 1 ? 97 : 84 ))
echo "disk: ${AVAIL_GB}G available, need ~${NEED_GB}G"
if [ "$AVAIL_GB" -lt $((NEED_GB + 20)) ]; then
  echo "ERROR: not enough headroom (want ${NEED_GB}G + 20G slack). Free space first."
  exit 1
fi

# ── file list ────────────────────────────────────────────────────────────────
MANIFEST="$(mktemp)"
trap 'rm -f "$MANIFEST"' EXIT
for i in $(seq 1 10); do
  if curl -sS --max-time 60 \
       "https://huggingface.co/api/models/$REPO/tree/main/checkpoints?recursive=true" \
       | "$PY" -c '
import sys, json, os
keep_recon = os.environ.get("WITH_RECON") == "1"
skip_lora = {"detail_enhancer.safetensors", "realism_boost.safetensors"}
for x in json.load(sys.stdin):
    if x.get("type") != "file":
        continue
    p = x["path"]
    if not keep_recon and p.startswith("checkpoints/recon/"):
        continue
    if p.startswith("checkpoints/lora/") and os.path.basename(p) in skip_lora:
        continue
    sys.stdout.write(p + "\t" + str(x["size"]) + "\n")
' > "$MANIFEST" && [ -s "$MANIFEST" ]; then
    break
  fi
  echo "listing attempt $i failed (DNS?); retrying in 10s"
  sleep 10
done
[ -s "$MANIFEST" ] || { echo "ERROR: could not list $REPO"; exit 1; }
export WITH_RECON

TOTAL=$(awk -F'\t' '{s+=$2} END {printf "%.1f", s/1e9}' "$MANIFEST")
echo "$(wc -l < "$MANIFEST") files, ${TOTAL} GB"

# ── fetch ────────────────────────────────────────────────────────────────────
fetch_one() {
  path="${1%%$'\t'*}"; size="${1##*$'\t'}"
  out="$REPO_ROOT/third_party/lyra/Lyra-2/$path"
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$have" = "$size" ]; then return 0; fi
  mkdir -p "$(dirname "$out")"
  # --speed-limit/--speed-time: abort if under 50 KB/s for 60 s, so a wedged
  # socket becomes a retry instead of an indefinite hang.
  curl -sSL -C - --retry 10 --retry-delay 5 --retry-all-errors \
       --connect-timeout 30 --speed-limit 50000 --speed-time 60 \
       -o "$out" "$BASE/$path"
  now=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$now" = "$size" ]; then
    echo "  ok   $path ($(( size / 1000000 )) MB)"
  else
    echo "  PART $path ($(( now / 1000000 ))/$(( size / 1000000 )) MB)"
    return 1
  fi
}
export -f fetch_one
export REPO_ROOT BASE

for attempt in $(seq 1 40); do
  echo "=== pass $attempt ($(du -sh "$DEST" 2>/dev/null | cut -f1) on disk) ==="
  if parallel_out=$(tr '\n' '\0' < "$MANIFEST" \
        | xargs -0 -P "$PARALLEL" -I{} bash -c 'fetch_one "$@"' _ {} 2>&1); then
    echo "$parallel_out" | grep -c '  ok ' >/dev/null
    echo "$parallel_out" | tail -5
    echo "=== all files complete on pass $attempt ==="
    break
  fi
  echo "$parallel_out" | grep 'PART' | head -5
  sleep 10
done

echo
du -sh "$DEST"/* 2>/dev/null
echo
# The inference script loads this by a hardcoded relative path.
NEG="$DEST/text_encoder/negative_prompt.pt"
[ -f "$NEG" ] && echo "negative_prompt.pt present" || echo "WARNING: $NEG missing"

# Report anything still short so a partial download is never mistaken for done.
awk -F'\t' -v root="$REPO_ROOT/third_party/lyra/Lyra-2/" '{
  cmd = "stat -c %s \"" root $1 "\" 2>/dev/null || echo 0"; cmd | getline have; close(cmd)
  if (have+0 != $2+0) { print "INCOMPLETE: " $1 " (" have "/" $2 ")"; n++ }
} END { if (n) { print n " file(s) incomplete — re-run this script"; exit 1 }
        else print "all files verified complete" }' "$MANIFEST"
