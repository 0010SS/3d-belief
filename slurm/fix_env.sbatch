#!/bin/bash
#SBATCH --job-name=fix_env
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/fix_env_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/fix_env_%j.err

# Rebuild pytorch3d ON a GPU node.
#
# The first build ran on the cpu partition, which has a newer glibc than the
# login node, so the extension failed to load with GLIBC_2.32 not found. Build
# where generation actually runs (l40s) and verify the import in the same job.
#
# Also re-pin numpy: something in the pytorch3d build pulled numpy 2.x, but
# SpMem pins 1.26.4 and open3d 0.19 requires numpy<2.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
ENVP=/weka/scratch/tshu2/zwen19/miniconda3/envs/spmem
PY=$ENVP/bin/python

echo "=== node: $(hostname) ==="; ldd --version | head -1

export CUDA_HOME=/weka/apps/software/extern/cuda/12.6.3
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUB_HOME="$CUDA_HOME/include"
export FORCE_CUDA=1
export MAX_JOBS=16
export TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0"

echo "=== re-pin numpy<2 and the packages that dragged numpy 2.x in ==="
# SpMem pins numpy 1.26.4 and open3d 0.19 requires numpy<2, but opencv 5.x and
# plyfile 1.1.4 declare numpy>=2. Pin those back to their numpy-1 compatible
# releases so the whole env is consistent.
$PY -m pip install --no-cache-dir \
  "numpy==1.26.4" "opencv-python-headless==4.10.0.84" "plyfile==1.0.3"

echo "=== rebuild pytorch3d on this node ==="
$PY -m pip uninstall -y pytorch3d
$PY -m pip install --no-cache-dir --no-build-isolation --force-reinstall \
  "git+https://github.com/facebookresearch/pytorch3d.git@stable"

echo "=== verify (must pass on a GPU node) ==="
cd $R/third_party/spmem
$PY - <<'PY'
import sys, os
S = "/weka/scratch/tshu2/zwen19/3d-belief/third_party/spmem"
sys.path.insert(0, S); sys.path.insert(0, S + "/tsdf")
import numpy, torch
print("numpy", numpy.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available())
import pytorch3d
from pytorch3d.renderer import PointsRasterizer, PointsRenderer, AlphaCompositor
print("pytorch3d", pytorch3d.__version__, "OK")
from demo_da3 import render_tracking_maps_from_cache
print("demo_da3 OK")
from models.cogvideox_tracking_ref import (
    CogVideoXImageToVideoPipelineTracking, CogVideoXTransformer3DModelTrackingRef)
print("SpMem pipeline classes OK")
import decord, imageio, open3d, cv2
print("io deps OK")

# tiny end-to-end render smoke test on GPU
import numpy as np
pts = np.random.randn(5000, 3).astype(np.float32); pts[:, 2] = np.abs(pts[:, 2]) + 1.0
cols = np.random.rand(5000, 3).astype(np.float32)
K = np.array([[187.2, 0, 360.0], [0, 184.8, 240.0], [0, 0, 1]], dtype=np.float64)
frames, masks = render_tracking_maps_from_cache(pts, cols, K, np.eye(4)[None], 480, 720, 0.008)
print("render smoke:", frames[0].shape, "coverage", float(masks[0].mean()))
PY
echo "=== convention gate (needs GPU: pytorch3d rasterises unbinned, CPU is O(H*W*P)) ==="
cd $R
NPZ=$(find outputs/spmem_inputs/obj_comp -name "step_000.npz" | head -1)
if [ -n "$NPZ" ]; then
  $PY scripts/spmem/validate_conventions.py --npz "$NPZ" --out outputs/spmem_validation
  echo "[validate] rc=$?"
else
  echo "[validate] SKIPPED - no Phase A0 exports yet"
fi

echo "[fix_env] DONE rc=$?"
