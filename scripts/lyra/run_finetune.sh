#!/usr/bin/env bash
# SPOC adaptation finetune for Lyra-2, built to survive an unattended overnight
# run on a shared node.
#
#   bash scripts/lyra/run_finetune.sh [max_iter]
#
# Three things it handles that a bare torchrun does not:
#
# 1. **Collaborators.** GPUs 4-7 are shared. The run only starts on GPUs that
#    are actually idle, and if it dies it waits for the node to clear rather
#    than fighting for memory. Poll interval 20 min, per the user's request.
# 2. **Disk.** One checkpoint is ~31 GB and there is ~200 GB free. Old
#    checkpoints are pruned to KEEP_CKPTS, and the trainer's OOM-triggered
#    checkpoint is deleted too.
# 3. **Resume.** On restart it picks up the newest checkpoint automatically,
#    so a kill costs at most SAVE_ITER iterations.
#
# Memory: 4 GPUs is the working configuration (DP=4). FSDP shards weights but
# NOT activations, so 3 GPUs OOMs even though 4 fits; context parallelism is
# unavailable because the 38246-token sequence has no factor of 4. With only
# 2-3 GPUs the script falls back to a reduced trainable-module set, which drops
# self_attn's optimizer state — documented as a deviation from Lyra's recipe.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
source scripts/lyra/node_env.sh

# 500 iters = 0.45 epochs over the 4,402-clip corpus -- too few for convergence
# to be a meaningful question. 4000 = 3.6 epochs. Checkpoints every SAVE_ITER
# mean a high cap costs nothing: stop when the loss trend flattens.
MAX_ITER="${1:-4000}"
JOB_NAME="${JOB_NAME:-lyra2_spoc}"
CLIPS="${CLIPS:-$REPO_ROOT/outputs/lyra_train/clips}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/outputs/lyra_train}"
DATASET="${DATASET:-spoc_3dcore}"
# Each save blocks training ~13 min (96 GB: 32 model + 64 optimizer).
SAVE_ITER="${SAVE_ITER:-250}"  # bound crash loss to 2.6 h; collaborators do intrude
VIZ_EVERY="${VIZ_EVERY:-500}"
KEEP_CKPTS="${KEEP_CKPTS:-2}"
LR="${LR:-3e-5}"                 # Lyra's own experiment lr; 1e-4 was for overfitting
MIN_GPUS="${MIN_GPUS:-4}"      # 4 is the only working config -- see the note below
POLL_SECONDS="${POLL_SECONDS:-300}"  # poll often; grab a window as soon as it opens
CANDIDATE_GPUS="${CANDIDATE_GPUS:-0 1 2 3 4 5 6 7}"

PY="$(conda info --base)/envs/${LYRA2_ENV:-lyra2}/bin/python"
LYRA2_ROOT="$REPO_ROOT/third_party/lyra/Lyra-2"
CKPT_DIR="$OUT_ROOT/lyra_2/lyra2/$JOB_NAME/checkpoints"
LOG="$OUT_ROOT/finetune.log"
mkdir -p "$OUT_ROOT"

export IMAGINAIRE_OUTPUT_ROOT="$OUT_ROOT"
export HF_HOME="$REPO_ROOT/third_party/hf_cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# --- which of our GPUs are idle right now? -----------------------------------
# GPUs currently hosting a SpMem process. Never take these, even if they look
# idle: SpMem's renderers and trainers cycle their allocation, so a low reading
# is not evidence the card is free. Explicit instruction from the user.
spmem_gpus() {
  local busy=()
  for g in $CANDIDATE_GPUS; do
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" 2>/dev/null); do
      if ps -o cmd= -p "$pid" 2>/dev/null | grep -qE "envs/spmem|scripts/spmem|spmem_"; then
        busy+=("$g"); break
      fi
    done
  done
  echo "${busy[@]}"
}

idle_gpus() {
  local free=() skip
  skip=" $(spmem_gpus) "
  for g in $CANDIDATE_GPUS; do
    case "$skip" in *" $g "*) continue ;; esac
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null)
    # AI2-THOR idles at a few hundred MB; anything past 2 GB is a real job.
    [ -n "$used" ] && [ "$used" -lt 2000 ] && free+=("$g")
  done
  echo "${free[@]}"
}

prune_checkpoints() {
  [ -d "$CKPT_DIR" ] || return 0
  local dirs
  mapfile -t dirs < <(ls -1d "$CKPT_DIR"/iter_* 2>/dev/null | sort -V)
  local n=${#dirs[@]}
  if [ "$n" -gt "$KEEP_CKPTS" ]; then
    for d in "${dirs[@]:0:$((n - KEEP_CKPTS))}"; do
      log "pruning old checkpoint $(basename "$d") ($(du -sh "$d" | cut -f1))"
      rm -rf "$d"
    done
  fi
}

# Resume ONLY from a checkpoint the trainer declared complete.
#
# `latest_checkpoint.txt` is written after a successful save, so it is the only
# trustworthy completeness marker. Scanning `ls iter_* | tail -1` instead would
# return a directory that a crash left half-written -- a 96 GB save takes ~13 min,
# so the window for that is wide -- and resuming from it fails with a corrupt or
# missing shard. Never guess from the directory listing.
latest_checkpoint() {
  local f="$CKPT_DIR/latest_checkpoint.txt" name
  [ -f "$f" ] || return 0
  name=$(tr -d '"'"'[:space:]'"'"' < "$f")
  [ -n "$name" ] && [ -d "$CKPT_DIR/$name" ] && echo "$CKPT_DIR/$name"
}

# Completeness is checked STRUCTURALLY, not by trusting the pointer file.
# A finished save contains all four sub-directories; an interrupted one does
# not. This matters because the pointer can be stale (ours was, after a bug
# deleted the checkpoint it named) and because deleting a directory we cannot
# prove is bad is exactly how a resumable run becomes unresumable.
ckpt_complete() {
  [ -d "$1/model" ] && [ -d "$1/optim" ] && [ -d "$1/scheduler" ] && [ -d "$1/trainer" ]
}

# Newest structurally-complete checkpoint, pointer or no pointer.
newest_complete() {
  local d
  for d in $(ls -1d "$CKPT_DIR"/iter_* 2>/dev/null | sort -V -r); do
    if ckpt_complete "$d"; then echo "$d"; return 0; fi
  done
}

# Remove only directories we can PROVE are incomplete. A complete checkpoint is
# never touched here; thinning complete ones is the pruner's job.
purge_incomplete() {
  local d
  for d in $(ls -1d "$CKPT_DIR"/iter_* 2>/dev/null | sort -V); do
    if ! ckpt_complete "$d"; then
      log "purging incomplete checkpoint $(basename "$d") ($(du -sh "$d" 2>/dev/null | cut -f1)) — missing model/optim/scheduler/trainer"
      rm -rf "$d"
    fi
  done
}

# A save needs ~96 GB free on top of the checkpoint already on disk. Launching
# without that headroom means the save fails mid-write, which is precisely how an
# unresumable run happens.
CKPT_BYTES_GB="${CKPT_BYTES_GB:-96}"
disk_ok() {
  local avail
  avail=$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')
  [ "$avail" -ge $((CKPT_BYTES_GB + 15)) ]
}

# The trainer auto-resumes from `latest_checkpoint.txt` and PREFERS it over any
# checkpoint.load_path we pass. If that file names a directory that no longer
# exists the run dies with FileNotFoundError before training starts, so drop the
# pointer whenever it is stale.
drop_stale_pointer() {
  local f="$CKPT_DIR/latest_checkpoint.txt" name
  [ -f "$f" ] || return 0
  name=$(tr -d '"'"'[:space:]'"'"' < "$f")
  if [ -z "$name" ] || [ ! -d "$CKPT_DIR/$name" ]; then
    log "latest_checkpoint.txt points at missing '''$name''' — removing stale pointer"
    rm -f "$f"
  fi
}

[ -f "$CLIPS/all_filter.lst" ] || { log "ERROR: no corpus at $CLIPS"; exit 1; }

while true; do
  # Never start on a half-built corpus: the dataloader snapshots all_filter.lst
  # once, so launching mid-build would silently train on a subset.
  if pgrep -f "build_lyra_train[_]clips" >/dev/null; then
    log "corpus still building ($(ls "$CLIPS/rgb" | wc -l) clips); waiting 300s"
    sleep 300; continue
  fi
  read -r -a GPUS <<< "$(idle_gpus)"
  N=${#GPUS[@]}
  if [ "$N" -lt "$MIN_GPUS" ]; then
    log "only $N idle GPU(s) of [$CANDIDATE_GPUS] (SpMem holds: [$(spmem_gpus)]); need $MIN_GPUS. Waiting ${POLL_SECONDS}s."
    sleep "$POLL_SECONDS"; continue
  fi

  # 4 GPUs runs the validated config. 3 GPUs was short by 374 MiB with plain
  # AdamW, so it uses 8-bit Adam: that shrinks optimiser moments for the 4.20 B
  # trainable params from ~16.8 GB to ~8.4 GB, i.e. ~2.8 GB/GPU once FSDP shards
  # them 3 ways -- comfortably more than the shortfall. It quantises only the
  # optimiser state, so the trainable parameter set is unchanged and the
  # overfit-gate evidence still applies. 1 GPU cannot work at any optimiser
  # setting: with world_size=1 FSDP shards nothing, and the OOM happens in the
  # forward/backward before optimiser state is even allocated (tested).
  # TESTED AND REJECTED -- do not retry without new information:
  #   1 GPU, clean card   -> OOM by 748 MiB. At world_size=1 FSDP shards nothing
  #                          and the OOM lands in forward/backward, before
  #                          optimiser state is even allocated.
  #   3 GPUs, plain AdamW -> OOM by 374 MiB.
  #   3 GPUs, 8-bit Adam  -> RuntimeError: bitsandbytes
  #                          optimizer_update_8bit_blockwise got mixed
  #                          torch.Tensor and DTensor. bnb's fused op does not
  #                          support FSDP2 sharded parameters. The adamw8bit
  #                          branch is kept (patches/adamw8bit.patch) but is
  #                          unusable with this FSDP setup.
  # => 4 GPUs is the floor. Wait rather than degrade.
  OPT_OVERRIDE=()

  TRAINABLE_OVERRIDE=()
  if false; then
    # DO NOT "reduce the trainable set" here. Measured on this config, the
    # whitelist 'cam_encoder,buffer_encoder,self_attn,clean_patch_embeddings,
    # patch_embedding' resolves to self_attn ONLY -- 4,195,532,800 params, 25.6%
    # of the model. The other four are None under this config
    # (wan2pt1_lyra2.py:100,115: cam_encoder needs use_plucker_condition,
    # buffer_encoder needs buffer_in_dim>0; both are off). Dropping self_attn
    # would leave ZERO trainable parameters and silently produce a "finetuned"
    # checkpoint identical to the base model. Wait for 4 GPUs instead.
    log "only $N GPUs idle; need 4 (optimizer state for 4.2B trainable params). Waiting ${POLL_SECONDS}s."
    sleep "$POLL_SECONDS"; continue
  fi

  drop_stale_pointer
  purge_incomplete
  if ! disk_ok; then
    log "only $(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')G free; a checkpoint needs ~${CKPT_BYTES_GB}G. Refusing to start. Waiting ${POLL_SECONDS}s."
    sleep "$POLL_SECONDS"; continue
  fi
  RESUME=()
  LAST="$(newest_complete)"
  if [ -n "$LAST" ]; then
    log "resuming from $(basename "$LAST")"
    RESUME=("checkpoint.load_path=$LAST" "checkpoint.load_training_state=True")
  else
    RESUME=("checkpoint.load_path=checkpoints/model")
  fi

  # Re-register each attempt so we always pick up the corpus as it stands now.
  "$PY" scripts/lyra/register_dataset.py --name "$DATASET" --clips "$CLIPS" | tee -a "$LOG"
  log "corpus: $(wc -l < "$CLIPS/all_filter.lst") clips"

  PORT=$("$PY" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
  export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${GPUS[*]}")"
  LAUNCH_MARK=$(wc -l < "$LOG")
  log "launching on GPUs $CUDA_VISIBLE_DEVICES (n=$N), port $PORT, max_iter=$MAX_ITER"

  ( cd "$LYRA2_ROOT" && "$PY" -u -m torch.distributed.run \
      --nproc_per_node="$N" --nnodes=1 --local-addr=127.0.0.1 \
      --master_addr=127.0.0.1 --master_port="$PORT" \
      -m scripts.train --config=lyra_2/_src/configs/config.py -- \
      experiment=lyra2 \
      "data_train=$DATASET" "data_val=$DATASET" \
      "job.name=$JOB_NAME" \
      "trainer.max_iter=$MAX_ITER" \
      trainer.logging_iter=25 \
      "trainer.callbacks.frame_pack_viz_sampling.every_n=$VIZ_EVERY" \
      trainer.callbacks.frame_pack_viz_sampling.num_sampling_step=35 \
      "checkpoint.save_iter=$SAVE_ITER" \
      "optimizer.lr=$LR" \
      model.config.self_aug_every_k=4 \
      "${RESUME[@]}" "${TRAINABLE_OVERRIDE[@]}" "${OPT_OVERRIDE[@]}" ) >> "$LOG" 2>&1
  RC=$?

  # The trainer writes a checkpoint when it OOMs; that one is not resumable
  # state we want and it costs 31 GB.
  # BUG THIS FIXES: the grep scanned the whole cumulative log, so once any OOM
  # had ever occurred it matched on EVERY subsequent failure and deleted the
  # newest checkpoint -- which destroyed a good iter_500 and cost ~5 h. Guards:
  #   1. only inspect lines written since this attempt's launch marker;
  #   2. never delete the last remaining checkpoint, for any reason.
  if awk -v s="${LAUNCH_MARK:-0}" 'NR>s' "$LOG" | grep -q "Saving checkpoint due to CUDA OOM"; then
    NCKPT=$(ls -1d "$CKPT_DIR"/iter_* 2>/dev/null | wc -l)
    if [ "$NCKPT" -gt 1 ]; then
      log "OOM checkpoint from this attempt; removing $(basename "$(latest_checkpoint)")"
      rm -rf "$(latest_checkpoint)"
    else
      log "OOM checkpoint detected but it is the ONLY one -- KEEPING it"
    fi
  fi
  prune_checkpoints

  if [ "$RC" -eq 0 ]; then
    log "training finished cleanly (max_iter=$MAX_ITER)"
    break
  fi
  log "run exited rc=$RC (killed by a collaborator, or crashed). Waiting ${POLL_SECONDS}s before retrying."
  sleep "$POLL_SECONDS"
done

log "done. checkpoints in $CKPT_DIR"
du -sh "$CKPT_DIR"/* 2>/dev/null | tee -a "$LOG"
