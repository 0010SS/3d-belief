#!/usr/bin/env bash
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief; S=$R/third_party/spmem
export HF_HOME=$R/third_party/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
P=/home/zwen19/scratchtshu2/zwen19/miniconda3/envs/3d-belief/bin/python
echo "[$(date +%T)] === spmem_ckpt ==="
$P -m huggingface_hub.commands.huggingface_cli download ysmikey/spmem_ckpt --local-dir $S/ckpt/spmem_ckpt 2>&1 | tail -3
echo "[$(date +%T)] === Qwen2.5-VL-7B-Instruct ==="
$P -m huggingface_hub.commands.huggingface_cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir $S/ckpt/Qwen2.5-VL-7B-Instruct 2>&1 | tail -3
echo "[$(date +%T)] === DA3NESTED-GIANT-LARGE ==="
$P -m huggingface_hub.commands.huggingface_cli download depth-anything/DA3NESTED-GIANT-LARGE --local-dir $S/ckpt/DA3NESTED-GIANT-LARGE 2>&1 | tail -3
echo "[$(date +%T)] === DONE ==="
du -sh $S/ckpt/* 2>/dev/null
