#!/usr/bin/env bash
# Seeded K-hypothesis sweep for the diversity eval: run the SAME pinned
# episode set through 3D-Belief and DFoT K times, varying only --seed, so the
# K outputs are genuinely different samples of the same scenes rather than
# different scenes entirely. See scripts/diversity/pin_episodes.py for why
# episodes must be pinned before this runs, and run_vision_comparison.sh for
# the checkpoint/env block this is modeled on.
#
# GPU 4 only. Does NOT run automatically as part of any other tooling — this
# script must be invoked explicitly, and only after operator go-ahead.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

CONDA_ENV="${CONDA_ENV:-3d-belief}"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/spoc}"
STAGE="${STAGE:-test}"
MODELS="${MODELS:-3d_belief,dfot}"

EPISODES_FILE="${EPISODES_FILE:-${REPO_ROOT}/outputs/diversity/episodes.txt}"
OUTPUT_ROOT_BASE="${OUTPUT_ROOT_BASE:-${REPO_ROOT}/outputs/diversity}"

NUM_HYPOTHESES="${NUM_HYPOTHESES:-10}"   # K = 10, fixed by spec
BASE_SEED="${BASE_SEED:-4242}"           # seeds are BASE_SEED + k, k in 0..K-1
MIN_FREE_GB="${MIN_FREE_GB:-40}"         # abort if free space drops below this

BELIEF_CHECKPOINT="${BELIEF_CHECKPOINT:-${REPO_ROOT}/checkpoints/3d_belief_spoc.pt}"
BELIEF_OBJ_PERMANENCE_MODE="${BELIEF_OBJ_PERMANENCE_MODE:-none}"
BELIEF_OBJ_PERMANENCE_OBSERVED_MODE="${BELIEF_OBJ_PERMANENCE_OBSERVED_MODE:-live}"
DFOT_CHECKPOINT="${DFOT_CHECKPOINT:-${REPO_ROOT}/checkpoints/dfot_finetune_spoc.ckpt}"
PYTORCH_CUDA_ALLOC_CONF_VALUE="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# GPU 4 only, per operator constraints — not overridable via env, GPU 4 shares
# a lyra2 training job on GPUs 0-3 that must never be touched by this sweep.
export CUDA_VISIBLE_DEVICES=4
export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/splat_belief:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/matplotlib"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF_VALUE}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    if command -v conda >/dev/null 2>&1; then
        set +u  # conda's activate.d scripts reference unbound vars
        eval "$(conda shell.bash hook)"
        conda activate "${CONDA_ENV}"
        set -u
        PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    else
        echo "PYTHON_BIN=${PYTHON_BIN} is not executable and conda is unavailable" >&2
        exit 1
    fi
fi

if [[ ! -f "${EPISODES_FILE}" ]]; then
    echo "Episodes file not found: ${EPISODES_FILE}. Run scripts/diversity/pin_episodes.py first." >&2
    exit 1
fi

mapfile -t EPISODE_TOKENS < <(grep -v '^[[:space:]]*$' "${EPISODES_FILE}")
if [[ "${#EPISODE_TOKENS[@]}" -eq 0 ]]; then
    echo "Episodes file ${EPISODES_FILE} has no episode tokens." >&2
    exit 1
fi

EPISODE_ARGS=()
for token in "${EPISODE_TOKENS[@]}"; do
    EPISODE_ARGS+=("--episode" "${token}")
done

IFS=',' read -r -a MODEL_ARR <<< "${MODELS}"

check_disk_or_abort() {
    local avail_gb
    avail_gb="$(df --output=avail -BG "${REPO_ROOT}" | tail -1 | tr -dc '0-9')"
    if [[ -z "${avail_gb}" ]]; then
        echo "[run_hypotheses] WARNING: could not determine free disk space; continuing." >&2
        return
    fi
    if (( avail_gb < MIN_FREE_GB )); then
        echo "[run_hypotheses] ABORT: only ${avail_gb} GB free on ${REPO_ROOT} (< ${MIN_FREE_GB} GB floor)." >&2
        exit 1
    fi
}

# episode_name mirrors EpisodeSpec.name for the --episode override path
# (kf0_idx == start_idx there): episode_{scene:06d}_{start:06d}_{kf1:06d}_{kf2:06d}
episode_name() {
    local token="$1" scene start kf1 kf2
    IFS=',' read -r scene start kf1 kf2 <<< "${token}"
    printf "episode_%06d_%06d_%06d_%06d" "${scene}" "${start}" "${kf1}" "${kf2}"
}

hyp_is_complete() {
    local hyp_dir="$1"
    [[ -f "${hyp_dir}/manifest.json" ]] || return 1
    local model name
    for model in "${MODEL_ARR[@]}"; do
        for token in "${EPISODE_TOKENS[@]}"; do
            name="$(episode_name "${token}")"
            [[ -f "${hyp_dir}/models/${model}/${name}/trace.json" ]] || return 1
        done
    done
    return 0
}

echo "Pinned episodes:      ${#EPISODE_TOKENS[@]} (from ${EPISODES_FILE})"
echo "Models:                ${MODELS}"
echo "Hypotheses (K):        ${NUM_HYPOTHESES}, seeds ${BASE_SEED}..$((BASE_SEED + NUM_HYPOTHESES - 1))"
echo "CUDA_VISIBLE_DEVICES:  ${CUDA_VISIBLE_DEVICES}"
echo "Output base:           ${OUTPUT_ROOT_BASE}"

for ((k = 0; k < NUM_HYPOTHESES; k++)); do
    seed=$((BASE_SEED + k))
    hyp_dir="${OUTPUT_ROOT_BASE}/hyp_${k}"

    if hyp_is_complete "${hyp_dir}"; then
        echo "[run_hypotheses] hyp_${k} (seed=${seed}) already complete, skipping: ${hyp_dir}"
        continue
    fi

    check_disk_or_abort

    echo "[run_hypotheses] hyp_${k}: seed=${seed} -> ${hyp_dir}"
    "${PYTHON_BIN}" -u scripts/vision_metrics/run_vision_predictions.py \
        --dataset-root "${DATASET_ROOT}" \
        --stage "${STAGE}" \
        --models "${MODELS}" \
        --seed "${seed}" \
        --output-root "${hyp_dir}" \
        --run-name "hyp_${k}" \
        --skip-existing \
        --belief-checkpoint "${BELIEF_CHECKPOINT}" \
        --belief-obj-permanence-mode "${BELIEF_OBJ_PERMANENCE_MODE}" \
        --belief-obj-permanence-observed-mode "${BELIEF_OBJ_PERMANENCE_OBSERVED_MODE}" \
        --dfot-checkpoint "${DFOT_CHECKPOINT}" \
        "${EPISODE_ARGS[@]}"
done

echo "Done. Per-hypothesis outputs under ${OUTPUT_ROOT_BASE}/hyp_<k>/"
