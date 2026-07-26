#!/usr/bin/env bash
# Single source of truth for this node's paths. Every SpMem script sources this
# instead of hardcoding a cluster path, so moving nodes means editing one file.
#
# Override any value from the environment before sourcing.

REPO_ROOT="${REPO_ROOT:-/home/ubuntu/jhu-tianmin/zwen19/3d-belief}"
CONDA_BASE="${CONDA_BASE:-/home/ubuntu/jhu-tianmin/miniconda3}"
DB_ENV="${DB_ENV:-$CONDA_BASE/envs/3d-belief}"          # AI2-THOR + VGGT + metrics
SPMEM_ENV="${SPMEM_ENV:-$CONDA_BASE/envs/spmem}"        # PyTorch3D + CogVideoX
CUDA_HOME="${CUDA_HOME:-/usr}"                          # system nvcc 12.8 (/usr/bin/nvcc)

export REPO_ROOT CONDA_BASE DB_ENV SPMEM_ENV CUDA_HOME
export HF_HOME="${HF_HOME:-$REPO_ROOT/third_party/hf_cache}"
export PYTHONUNBUFFERED=1

# MANDATORY. ~/.local/lib/python3.10/site-packages on this node holds ~944
# packages left by unrelated agent runs, including __editable__*.pth finders for
# pandas / dask / xarray. Those finders install meta-path hooks that hijack the
# import name *globally*, regardless of sys.path order — so `import pandas` in
# either conda env was resolving to a random pandas-dev checkout on NFS. pandas
# is in the metric-aggregation path (scripts/calculate_metrics/*), so this is a
# correctness issue, not just hygiene. It also makes pip treat those packages as
# already-installed and skip them, which silently produces an incomplete env.
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# This node has 8x H100 80GB shared with other users. SPMEM_OFFLOAD=0 needs a
# GPU with ~80 GB free; pick the free GPU explicitly with CUDA_VISIBLE_DEVICES.
export SPMEM_SEED="${SPMEM_SEED:-4242}"
