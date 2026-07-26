#!/usr/bin/env bash
# Build the `lyra2` conda env. Follows Lyra-2/INSTALL.md exactly; the only
# additions are idempotence (safe to re-run after a failed step) and logging.
#
#   bash scripts/lyra/setup_env.sh
#
# Takes roughly an hour: flash-attn and transformer_engine are compiled from
# source. The node has CUDA 12.8 and H100s, which is Lyra-2's tested config.
set -euo pipefail

ENV_NAME="${LYRA2_ENV:-lyra2}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LYRA2_ROOT="$REPO_ROOT/third_party/lyra/Lyra-2"

[ -d "$LYRA2_ROOT" ] || {
  echo "ERROR: $LYRA2_ROOT missing. Clone it first:"
  echo "  git clone --recursive https://github.com/nv-tlabs/lyra.git third_party/lyra"
  exit 1
}
[ -f "$LYRA2_ROOT/lyra_2/_src/inference/vipe/setup.py" ] || {
  echo "ERROR: the vipe submodule is not checked out. From third_party/lyra run:"
  echo "  git submodule update --init --recursive Lyra-2/lyra_2/_src/inference/vipe"
  exit 1
}

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

# This node has packages in ~/.local/lib/python3.10/site-packages with broken
# metadata. Without this, pip resolves against them and dies trying to uninstall
# one ("error: uninstall-no-record-file"), and the env would silently import
# them at runtime.
export PYTHONNOUSERSITE=1

step() { echo; echo "=== $* ==="; }

# DNS on this node fails intermittently ("Could not resolve host: github.com"),
# which has killed the MoGe, gsplat and checkpoint fetches. Retry anything that
# touches the network.
retry() {
  local n=0
  until "$@"; do
    n=$((n + 1))
    [ "$n" -ge 6 ] && { echo "FAILED after $n attempts: $*"; return 1; }
    echo "  retry $n/6 in 20s: $*"
    sleep 20
  done
}

if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
  step "1/7 create env"
  conda create -n "$ENV_NAME" python=3.10 pip cmake ninja libgl ffmpeg packaging \
    -c conda-forge -y
  CONDA_BACKUP_CXX="" conda install -n "$ENV_NAME" gcc=13.3.0 gxx=13.3.0 eigen zlib \
    -c conda-forge -y
fi

if [ ! -x "$CONDA_BASE/envs/$ENV_NAME/bin/nvcc" ]; then
  # INSTALL.md omits `-c conda-forge` here. Without it the solver only sees
  # gxx_linux-64 from defaults (5.4/7.2/11.2/14.3/15.2), none of which match the
  # gxx 13.3.0 installed above, and the solve fails. The host CUDA is not a
  # substitute: it ships nvcc and headers but no dev libraries.
  step "2/7 CUDA 12.8 toolkit inside the env"
  conda install -n "$ENV_NAME" cuda -c nvidia/label/cuda-12.8.0 -c conda-forge -y
else
  echo "cuda toolkit already present in '$ENV_NAME'; skipping"
fi

# conda's activate.d hooks (activate-gcc_linux-64.sh) reference unset variables,
# so `set -u` has to come off across the activation.
set +u
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX"
SITE="$CONDA_PREFIX/lib/python3.10/site-packages"
export CPATH="$CUDA_HOME/include:$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:$SITE/nvidia/nvtx/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$SITE/torch/lib:$SITE/nvidia/cuda_runtime/lib:$SITE/nvidia/cudnn/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"

cd "$LYRA2_ROOT"

step "3/7 torch 2.7.1 + torchvision 0.22.1 (cu128)"
python -c "import torch,sys; sys.exit(0 if torch.__version__.startswith('2.7.1') else 1)" 2>/dev/null \
  || retry python -m pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu128

step "4/7 requirements.txt (--no-deps) + MoGe"
retry python -m pip install --no-deps -r requirements.txt
python -c "import moge.model.v1" 2>/dev/null \
  || retry python -m pip install "git+https://github.com/microsoft/MoGe.git"

step "5/7 transformer_engine"
if ! python -c "import transformer_engine.pytorch" 2>/dev/null; then
  # Unpinned (as INSTALL.md has it) now resolves to 2.17.0, whose ep.cpp includes
  # torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp — a path that only
  # exists from torch 2.8. torch 2.7.1 has it one level up, so the build fails.
  # 2.5.0 is the release contemporaneous with torch 2.7.
  retry python -m pip install --no-build-isolation "transformer_engine[pytorch]==${TE_VERSION:-2.5.0}"
fi
# transformer_engine looks for nvidia/cudart; the wheel ships nvidia/cuda_runtime.
ln -sfn "$SITE/nvidia/cuda_runtime" "$SITE/nvidia/cudart"

step "6/7 flash-attn 2.6.3 (compiled from source)"
python -c "import flash_attn" 2>/dev/null \
  || MAX_JOBS="${MAX_JOBS:-32}" python -m pip install --no-build-isolation --no-binary :all: flash-attn==2.6.3

step "7/7 vendored CUDA extensions (vipe, depth_anything_3)"
# requirements.txt is installed with --no-deps, so hatchling arrives without its
# own dependencies. With --no-build-isolation the vipe/DA3 builds then fail at
# "No module named 'pathspec'". Install hatchling's runtime deps explicitly.
retry python -m pip install --no-deps pathspec pluggy trove-classifiers calver asciitree \
  absl-py grpcio markdown tensorboard-data-server
python -c "import vipe_ext" 2>/dev/null \
  || retry env USE_SYSTEM_EIGEN=1 python -m pip install --no-build-isolation -e 'lyra_2/_src/inference/vipe'
python -c "import depth_anything_3.api" 2>/dev/null \
  || retry python -m pip install --no-build-isolation -e 'lyra_2/_src/inference/depth_anything_3'

step "verify"
PYTHONPATH=. python -c "
import torch, flash_attn, transformer_engine.pytorch, vipe_ext, depth_anything_3.api, moge.model.v1
print('torch:', torch.__version__, '| cuda available:', torch.cuda.is_available())
print('devices:', torch.cuda.device_count())
print('all imports OK')
"
PYTHONPATH=. python -m lyra_2._src.inference.lyra2_custom_traj_inference --help >/dev/null \
  && echo "lyra2_custom_traj_inference --help OK"

echo
echo "Done. In new shells:  conda activate $ENV_NAME && source scripts/lyra/node_env.sh"
