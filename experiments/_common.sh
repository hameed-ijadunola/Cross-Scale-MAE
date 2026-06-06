#!/bin/bash
# experiments/_common.sh
# Shared utilities sourced by every SLURM experiment script.
#
# Provides:
#   setup_environment  — activates the crossmae conda env, prints versions
#   expand_params_for_parallel — splits params{} into FIXED_ARGS + SWEEP_* vars
#   print_summary      — shows what will run before launch
#   countdown          — N-second abort window
#   print_delim        — section separator
#
# Variables set after sourcing (available to the calling script):
#   SCRIPT_NAME   — basename of the calling script without .sh
#   SAVE_DIR      — $PROJECT_ROOT/weights/$SCRIPT_NAME
#   PARALLEL_JOBS — jobs to run concurrently (default 1; override before calling
#                   expand_params_for_parallel if you have multiple GPUs)
#   FIXED_ARGS    — "--key val ..." for single-valued params  (set by expand_*)
#   SWEEP_PLACEHOLDERS — "--key {1} ..." for multi-valued params  (set by expand_*)
#   SWEEP_VALUES  — "::: v1 v2 ::: ..."                          (set by expand_*)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_CONDA_SH="/sw/isaac/applications/anaconda3/2021.05/rhel8_gcc10.2.0/anaconda3-2021.05/etc/profile.d/conda.sh"
_CONDA_ENV="crossmae"

# ---------------------------------------------------------------------------
# Derived variables — computed at source time from the caller's context
# ---------------------------------------------------------------------------
SCRIPT_NAME="$(basename "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}" .sh)"
SAVE_DIR="${PROJECT_ROOT}/weights/${SCRIPT_NAME}"
PARALLEL_JOBS=1   # increase if requesting >1 GPU per SLURM task

# ---------------------------------------------------------------------------
# setup_environment
# ---------------------------------------------------------------------------
setup_environment() {
    echo "[env] Sourcing conda from ${_CONDA_SH}"
    # shellcheck disable=SC1090
    source "${_CONDA_SH}" || { echo "FATAL: cannot source conda.sh" >&2; return 1; }
    conda activate "${_CONDA_ENV}" || { echo "FATAL: cannot activate ${_CONDA_ENV}" >&2; return 1; }

    echo "[env] Python  : $(python --version 2>&1)"
    echo "[env] PyTorch : $(python -c 'import torch; print(torch.__version__)' 2>&1)"
    echo "[env] CUDA    : $(python -c 'import torch; print(torch.version.cuda)' 2>&1)"
    echo "[env] GPU(s)  : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd ',' -)"
    echo "[env] Workers : ${SLURM_CPUS_PER_GPU:-auto} cpus/gpu"
    mkdir -p "${SAVE_DIR}"
    return 0
}

# ---------------------------------------------------------------------------
# expand_params_for_parallel
#
# Reads the caller's `params` associative array.
# Keys with a single word → fixed CLI args  (FIXED_ARGS)
# Keys with multiple words → sweep dimension (SWEEP_PLACEHOLDERS / SWEEP_VALUES)
#
# Keys are sorted alphabetically so placeholder indices are deterministic.
# ---------------------------------------------------------------------------
expand_params_for_parallel() {
    FIXED_ARGS=""
    SWEEP_PLACEHOLDERS=""
    SWEEP_VALUES=""
    local sweep_idx=1

    # sort keys for reproducible index assignment
    local sorted_keys=()
    while IFS= read -r k; do
        sorted_keys+=("$k")
    done < <(for k in "${!params[@]}"; do echo "$k"; done | sort)

    for key in "${sorted_keys[@]}"; do
        local val="${params[$key]}"
        local word_count
        word_count=$(echo "$val" | wc -w)

        if [ "$word_count" -gt 1 ]; then
            SWEEP_PLACEHOLDERS+="--${key} {${sweep_idx}} "
            SWEEP_VALUES+="::: ${val} "
            ((sweep_idx++))
        else
            FIXED_ARGS+="--${key} ${val} "
        fi
    done

    export FIXED_ARGS SWEEP_PLACEHOLDERS SWEEP_VALUES
}

# ---------------------------------------------------------------------------
# print_summary
# ---------------------------------------------------------------------------
print_summary() {
    print_delim "## Experiment: ${SCRIPT_NAME}"
    echo "  Save dir  : ${SAVE_DIR}"
    echo "  Fixed args: ${FIXED_ARGS}"
    if [ -n "${SWEEP_PLACEHOLDERS}" ]; then
        echo "  Sweep     : ${SWEEP_PLACEHOLDERS}"
        echo "  Values    : ${SWEEP_VALUES}"
    fi
    echo "  Jobs/node : ${PARALLEL_JOBS}"
    print_delim
}

# ---------------------------------------------------------------------------
# countdown  [seconds=5]
# ---------------------------------------------------------------------------
countdown() {
    local n="${1:-5}"
    printf "Starting in %d seconds — Ctrl-C to abort\n" "$n"
    for i in $(seq "$n" -1 1); do
        printf "  %d...\n" "$i"
        sleep 1
    done
    echo ""
}

# ---------------------------------------------------------------------------
# print_delim  [label]
# ---------------------------------------------------------------------------
print_delim() {
    local label="${1:-}"
    echo ""
    echo "================================================================================"
    [ -n "$label" ] && echo "$label"
    echo "================================================================================"
    echo ""
}
