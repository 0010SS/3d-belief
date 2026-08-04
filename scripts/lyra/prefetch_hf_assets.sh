#!/usr/bin/env bash
# Pre-fetch every Hugging Face asset the Lyra-2 generation path pulls at runtime,
# so generation can run with HF_HUB_OFFLINE=1.
#
#   bash scripts/lyra/prefetch_hf_assets.sh
#
# Why this exists: generation reaches for these lazily, mid-run. On a node whose
# DNS fails intermittently that turns into a crash hours into a sweep, and
# HF_HUB_OFFLINE=1 (which we want, so a transient DNS failure can't stall a
# 2,589-chunk run) makes any missing asset a hard error instead. Fetch them all
# up front, verify, then run offline.
#
# The cache also gets wiped when someone reclaims disk space, so this is
# re-runnable and cheap when everything is already present.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HF_HOME="${HF_HOME:-$REPO_ROOT/third_party/hf_cache}"
export PYTHONNOUSERSITE=1
export RES_OPTIONS="timeout:1 attempts:1"
unset HF_HUB_OFFLINE
PY="$(conda info --base)/envs/${LYRA2_ENV:-lyra2}/bin/python"

echo "HF_HOME=$HF_HOME"
for attempt in $(seq 1 12); do
  echo "=== attempt $attempt ==="
  "$PY" - <<'EOF' && break
import sys
ok = True

def step(name, fn):
    global ok
    try:
        fn(); print(f"  OK   {name}", flush=True)
    except Exception as e:
        ok = False; print(f"  FAIL {name}: {type(e).__name__} {str(e)[:110]}", flush=True)

# UMT5 tokenizer — text conditioning for every generated chunk
def umt5():
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained("google/umt5-xxl")
step("google/umt5-xxl tokenizer", umt5)

# xlm-roberta — the CLIP image encoder's text tower
def xlmr():
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained("xlm-roberta-large")
step("xlm-roberta-large tokenizer", xlmr)

# DA3 — depth for the warp, run on every chunk
def da3():
    from huggingface_hub import snapshot_download
    snapshot_download("depth-anything/DA3NESTED-GIANT-LARGE-1.1", max_workers=4)
step("DA3NESTED-GIANT-LARGE-1.1", da3)

# MoGe — scale alignment of the DA3 depth
def moge():
    from huggingface_hub import snapshot_download
    snapshot_download("Ruicheng/moge-vitl", max_workers=4)
step("Ruicheng/moge-vitl", moge)

sys.exit(0 if ok else 1)
EOF
  echo "  incomplete; retrying in 15s"
  sleep 15
done

echo
echo "=== verifying everything resolves OFFLINE ==="
HF_HUB_OFFLINE=1 "$PY" - <<'EOF'
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
for name, fn in [
    ("umt5-xxl",   lambda: AutoTokenizer.from_pretrained("google/umt5-xxl")),
    ("xlm-roberta",lambda: AutoTokenizer.from_pretrained("xlm-roberta-large")),
    ("DA3",        lambda: snapshot_download("depth-anything/DA3NESTED-GIANT-LARGE-1.1", local_files_only=True)),
    ("MoGe",       lambda: snapshot_download("Ruicheng/moge-vitl", local_files_only=True)),
]:
    try:
        fn(); print(f"  offline OK   {name}")
    except Exception as e:
        print(f"  offline FAIL {name}: {type(e).__name__}")
EOF
du -shL "$HF_HOME" 2>/dev/null
