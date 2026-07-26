#!/usr/bin/env bash
# Create the `spmem` conda env for SpMem Phase-A generation and the SPOC finetune.
#
# Scope: this env only needs to (a) render tracking maps with PyTorch3D, (b) run
# the CogVideoX-based SpMem pipeline, and (c) run SpMem's own trainer. It
# deliberately does NOT contain VGGT or AI2-THOR — those stay in the `3d-belief`
# env (see SPMEM.md §4.2), which is what keeps the geometry/metric path
# bit-identical to the DFoT-VGGT row.
#
# Pins follow third_party/spmem/requirements.txt, with two deliberate deviations:
#   * torch is built for cu128 rather than the pinned cu126, to match this node's
#     system nvcc (12.8). PyTorch3D is compiled from source against CUDA_HOME, so
#     a toolkit/torch mismatch there is the one thing worth avoiding. cu128 also
#     covers Blackwell (sm_120) if this ever moves off H100.
#   * flash_attn is skipped. CogVideoX ships its own attention processor that
#     splits the fused text+visual sequence; swapping in flash/xformers attention
#     breaks it (226-vs-17550 shape error). torch SDPA is already efficient.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/spmem/node_env.sh"

ENV_NAME="${ENV_NAME:-spmem}"
CONDA="$CONDA_BASE/bin/conda"

echo "[spmem-env] === creating conda env '${ENV_NAME}' (python 3.10) ==="
if [ ! -d "${CONDA_BASE}/envs/${ENV_NAME}" ]; then
  "$CONDA" create -n "${ENV_NAME}" python=3.10 -y || exit 1
else
  echo "[spmem-env] env already exists — reusing"
fi

PY="${CONDA_BASE}/envs/${ENV_NAME}/bin/python"
PIP="${PY} -m pip"

# node_env.sh exports PYTHONNOUSERSITE=1, which pip inherits. Without it pip sees
# ~/.local's 944 stray packages as already-installed and skips them, leaving an
# env that only works while ~/.local happens to be on sys.path.
# The constraint file pins numpy for *every* transitive resolution: several deps
# (numba, scikit-image, torchao) will otherwise pull numpy 2.x, and the resulting
# 1.x/2.x ABI split shows up much later as
# "ValueError: All ufuncs must have type `numpy.ufunc`" from scipy.special.
CONSTRAINTS="$(mktemp -t spmem-constraints-XXXX.txt)"
echo "numpy==1.26.4" > "$CONSTRAINTS"
export PIP_CONSTRAINT="$CONSTRAINTS"
trap 'rm -f "$CONSTRAINTS"' EXIT

echo "[spmem-env] CUDA_HOME=${CUDA_HOME}"
nvcc --version | tail -2

echo "[spmem-env] === torch 2.7.1+cu128 ==="
$PIP install --no-cache-dir torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128 || exit 1

echo "[spmem-env] === numpy pin (pytorch3d/open3d/numba need numpy<2) ==="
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

echo "[spmem-env] === trainer deps (SpMem's own recipe) ==="
$PIP install --no-cache-dir \
  wandb deepspeed==0.18.5 bitsandbytes torchao pandas timm==0.6.7 \
  moviepy==1.0.3 || exit 1

echo "[spmem-env] === pytorch3d (CUDA build from source; slow) ==="
if $PY -c "from pytorch3d.renderer import PointsRasterizer" 2>/dev/null; then
  echo "[spmem-env] pytorch3d already built and importable — skipping the rebuild"
else
  export FORCE_CUDA=1
  export MAX_JOBS="${MAX_JOBS:-32}"
  # H100 = sm_90. Include 8.0/8.9 so the same env runs on A100/L40S, and 12.0 for
  # Blackwell (needs the cu128 torch above; cu126 has no sm_120 kernels).
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.9;9.0}"
  $PIP install --no-cache-dir --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@stable" || {
      echo "[spmem-env] ERROR: pytorch3d build failed"; exit 1; }
fi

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
import accelerate, wandb, decord, imageio  # noqa: F401
print("trainer deps OK")
PY

echo "[spmem-env] DONE."
