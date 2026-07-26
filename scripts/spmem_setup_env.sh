#!/usr/bin/env bash
# Create the `spmem` conda env for SpMem Phase-A generation.
#
# Scope: this env only needs to (a) render tracking maps with PyTorch3D and
# (b) run the CogVideoX-based SpMem pipeline. It deliberately does NOT contain
# VGGT or AI2-THOR — those stay in the `3d-belief` env (see SPMEM.md §4.2), which
# is what lets us keep the geometry/metric path bit-identical to the DFoT-VGGT row.
#
# Pins follow third_party/spmem/requirements.txt. CUDA 12.6 is loaded to match
# the cu126 torch build so the PyTorch3D CUDA extension compiles against the
# same toolkit.
set -uo pipefail

ENV_NAME="${ENV_NAME:-spmem}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="$(conda info --base)"

echo "[spmem-env] === creating conda env '${ENV_NAME}' (python 3.10) ==="
if [ ! -d "${CONDA_BASE}/envs/${ENV_NAME}" ]; then
  conda create -n "${ENV_NAME}" python=3.10 -y || exit 1
else
  echo "[spmem-env] env already exists — reusing"
fi

PY="${CONDA_BASE}/envs/${ENV_NAME}/bin/python"
PIP="${PY} -m pip"

echo "[spmem-env] === loading CUDA 12.6 toolkit ==="
source /apps/lmod/lmod/init/bash 2>/dev/null || true
module load cuda/12.6.3 2>/dev/null || echo "[spmem-env] WARN: module load failed, falling back to system nvcc"
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}"
echo "[spmem-env] CUDA_HOME=${CUDA_HOME}"
nvcc --version | tail -2

echo "[spmem-env] === torch 2.7.1+cu126 ==="
$PIP install --no-cache-dir torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu126 || exit 1

echo "[spmem-env] === numpy pin (pytorch3d/open3d need numpy<2) ==="
$PIP install --no-cache-dir "numpy==1.26.4" || exit 1

echo "[spmem-env] === diffusers stack (SpMem pins) ==="
$PIP install --no-cache-dir \
  diffusers==0.32.0 transformers==4.51.3 accelerate==1.12.0 peft==0.14.0 \
  safetensors sentencepiece huggingface_hub==0.36.1 || exit 1

echo "[spmem-env] === runtime deps ==="
$PIP install --no-cache-dir \
  "opencv-python-headless" imageio imageio-ffmpeg decord==0.6.0 \
  open3d==0.19.0 einops==0.7.0 scipy==1.15.3 scikit-image scikit-learn \
  numba trimesh plyfile omegaconf easydict tqdm matplotlib \
  qwen-vl-utils==0.0.14 av || exit 1

echo "[spmem-env] === pytorch3d (CUDA build from source; slow) ==="
export FORCE_CUDA=1
export MAX_JOBS=8
# L40S=sm_89, A100=sm_80, H100=sm_90 — build for all three so Phase A can run
# on whichever partition has capacity.
export TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0"
$PIP install --no-cache-dir --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@stable" || {
    echo "[spmem-env] ERROR: pytorch3d build failed"; exit 1; }

echo "[spmem-env] === verification ==="
$PY - <<'PY'
import torch
print("torch      ", torch.__version__, "cuda", torch.version.cuda)
import diffusers, transformers, numpy
print("diffusers  ", diffusers.__version__)
print("transformers", transformers.__version__)
print("numpy      ", numpy.__version__)
import pytorch3d
from pytorch3d.renderer import PointsRasterizer  # noqa: F401
print("pytorch3d  ", pytorch3d.__version__, "(renderer import OK)")
import open3d
print("open3d     ", open3d.__version__)
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler  # noqa: F401
print("CogVideoX classes OK")
PY

echo "[spmem-env] DONE."
