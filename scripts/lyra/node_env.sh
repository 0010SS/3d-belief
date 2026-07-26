#!/usr/bin/env bash
# Environment for the `lyra2` conda env. Source it, don't execute it.
#
#   source scripts/lyra/node_env.sh
#
# Lyra-2 ships its own CUDA toolkit inside the conda prefix and links against
# the pip-installed cudnn/nccl, so both CPATH and LD_LIBRARY_PATH must point
# there for flash-attn / transformer_engine / vipe_ext to build *and* load.
# Mirrors Lyra-2/INSTALL.md steps 4 and 8.

LYRA2_ENV="${LYRA2_ENV:-lyra2}"
CONDA_BASE="$(conda info --base)"
export CONDA_PREFIX="${CONDA_BASE}/envs/${LYRA2_ENV}"
export CUDA_HOME="$CONDA_PREFIX"

SITE="$CONDA_PREFIX/lib/python3.10/site-packages"
export CPATH="$CUDA_HOME/include:$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:$SITE/nvidia/nvtx/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$SITE/torch/lib:$SITE/nvidia/cuda_runtime/lib:$SITE/nvidia/cudnn/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Lyra-2 resolves several paths relative to cwd (e.g. the negative-prompt
# tensor at checkpoints/text_encoder/negative_prompt.pt).
export LYRA2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../third_party/lyra/Lyra-2" && pwd)"
export PYTHONPATH="$LYRA2_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Recommended by Lyra-2's README for the 5B-scale sampler.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ~/.local/lib/python3.10/site-packages on this node contains packages with
# broken metadata that would otherwise shadow the env's own.
export PYTHONNOUSERSITE=1

# This node exposes ~1,444 veth/bridge interfaces. torch.distributed's interface
# auto-discovery enumerates them all over netlink and the launcher hangs in
# uninterruptible D state at netlink_dump before any rank spawns (symptom:
# "[c10d] The hostname of the client socket cannot be retrieved. err=-3").
# Everything here is single-node, so pin the transport to loopback.
# See SPMEM.md §10.8 hazard 2 — the same failure hit the SpMem trainer.
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export MASTER_ADDR=127.0.0.1

# This node's hostname (192-222-52-157) is NOT in /etc/hosts, so every
# getaddrinfo/gethostbyaddr falls through to a flaky DNS server and blocks for
# 20-25 s. torch.distributed's c10d store resolves the local hostname at
# startup, so the launcher wedges before any rank spawns, emitting
# "[c10d] The hostname of the client socket cannot be retrieved. err=-3"
# (err=-3 is EAI_AGAIN). glibc honours RES_OPTIONS, which makes the lookup fail
# fast instead of hanging — no root needed. This is the missing piece for
# SPMEM.md §10.8 hazard 2: the NCCL/GLOO interface pinning below is necessary
# but NOT sufficient, because the wedge happens in name resolution first.
export RES_OPTIONS="timeout:1 attempts:1"
