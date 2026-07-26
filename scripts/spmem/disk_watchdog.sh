#!/usr/bin/env bash
# Guard the shared, near-full volume while a long job runs.
#
# Every INTERVAL seconds: log free space, and if it drops below THRESHOLD_GB run
# cleanup_disk.sh. cleanup only removes provably-redundant intermediates, so it
# is safe to trigger automatically; it will not touch model weights, Phase A0
# exports, rendered clips, or a final transformer.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."

INTERVAL="${INTERVAL:-900}"
THRESHOLD_GB="${THRESHOLD_GB:-60}"
LOG="${LOG:-logs/disk_watchdog.log}"
mkdir -p "$(dirname "$LOG")"

free_gb() { df -BG / | tail -1 | awk '{gsub("G","",$4); print $4}'; }

echo "[watchdog] start $(date); threshold ${THRESHOLD_GB}G, every ${INTERVAL}s" >> "$LOG"
while true; do
  F=$(free_gb)
  echo "[$(date +%F_%T)] free=${F}G  outputs=$(du -sh outputs 2>/dev/null | cut -f1)" >> "$LOG"
  if [ "$F" -lt "$THRESHOLD_GB" ]; then
    echo "[$(date +%F_%T)] BELOW THRESHOLD -> cleanup" >> "$LOG"
    bash scripts/spmem/cleanup_disk.sh --yes >> "$LOG" 2>&1
    echo "[$(date +%F_%T)] after cleanup free=$(free_gb)G" >> "$LOG"
  fi
  sleep "$INTERVAL"
done
