#!/bin/bash
#SBATCH --job-name=spoc_extract
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/weka/scratch/tshu2/zwen19/3d-belief/logs/spoc_extract_%j.out
#SBATCH --error=/weka/scratch/tshu2/zwen19/3d-belief/logs/spoc_extract_%j.err

# Reassemble and extract the SPOC re-rendered train split once all 9 parts have
# downloaded. This is the corpus dfot_finetune_spoc.ckpt was trained on, so
# adapting SpMem on it is what makes the two rows comparable (SPMEM.md §5.1).
#
# Disk: parts ~881GB + reassembled zip ~881GB. The parts are deleted as soon as
# the zip verifies, before extraction, to keep the peak down.
set -uo pipefail
R=/weka/scratch/tshu2/zwen19/3d-belief
P=$R/data/all_rerendered_root_parts
Z=$R/data/all_rerendered_root.zip

cd $R
echo "=== parts present ==="; ls -la $P/ | tail -12
n=$(ls $P/all_rerendered_root.zip.part_* 2>/dev/null | wc -l)
if [ "$n" -ne 9 ]; then
  echo "ERROR: expected 9 parts, found $n — download incomplete. Aborting."
  exit 1
fi

echo "=== free space ==="; df -h /weka/scratch | tail -1

if [ ! -f "$Z" ]; then
  echo "=== reassembling -> $Z ==="
  cat $P/all_rerendered_root.zip.part_* > "$Z" || { echo "cat failed"; exit 1; }
fi
ls -lh "$Z"

echo "=== verifying zip ==="
unzip -t "$Z" > /tmp/ziptest_$$.log 2>&1
rc=$?
tail -3 /tmp/ziptest_$$.log
if [ $rc -ne 0 ]; then
  echo "ERROR: zip failed integrity check (rc=$rc). Keeping parts, not extracting."
  exit 1
fi

echo "=== zip OK; reclaiming parts ==="
rm -rf "$P"

echo "=== extracting ==="
mkdir -p $R/data/all_rerendered_root
unzip -q -o "$Z" -d $R/data/ || { echo "unzip failed"; exit 1; }
echo "=== extracted ==="; du -sh $R/data/all_rerendered_root 2>/dev/null
ls $R/data/all_rerendered_root | head -5
echo "=== reclaiming zip ==="
rm -f "$Z"
df -h /weka/scratch | tail -1
echo "[extract] DONE"
