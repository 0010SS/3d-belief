#!/usr/bin/env bash
# Download the three SpMem checkpoints into third_party/spmem/ckpt (~47 GB).
#
# Uses snapshot_download rather than the CLI: huggingface_hub 1.x dropped the
# `huggingface_hub.commands.huggingface_cli` entry point, and the python API is
# stable across both 0.x and 1.x.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/spmem/node_env.sh"
export HF_HUB_ENABLE_HF_TRANSFER=0

"$DB_ENV/bin/python" - "$REPO_ROOT/third_party/spmem/ckpt" <<'PY'
import sys, time
from pathlib import Path
from huggingface_hub import snapshot_download

ckpt_root = Path(sys.argv[1])
REPOS = [
    ("ysmikey/spmem_ckpt", "spmem_ckpt"),
    ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct"),
    ("depth-anything/DA3NESTED-GIANT-LARGE", "DA3NESTED-GIANT-LARGE"),
]
for repo_id, name in REPOS:
    dest = ckpt_root / name
    print(f"[{time.strftime('%T')}] === {repo_id} -> {dest} ===", flush=True)
    t0 = time.time()
    snapshot_download(repo_id=repo_id, local_dir=str(dest), max_workers=8)
    print(f"[{time.strftime('%T')}] done in {time.time()-t0:.0f}s", flush=True)
print("ALL DOWNLOADS COMPLETE", flush=True)
PY

du -sh "$REPO_ROOT"/third_party/spmem/ckpt/* 2>/dev/null
