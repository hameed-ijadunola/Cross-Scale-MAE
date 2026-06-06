#!/bin/bash
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-gpu=16
#SBATCH --qos=ai-tenn
#SBATCH --partition=ai-tenn
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x/%j.out

die() { echo "FATAL: $*" >&2; return 1 2>/dev/null || exit 1; }

_start_dir="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}"
command -v git >/dev/null 2>&1 || die "git not on PATH"

PROJECT_ROOT="$(git -C "$_start_dir" rev-parse --show-toplevel 2>/dev/null)" \
    || die "Cannot find git repo root from: $_start_dir"

source "$PROJECT_ROOT/experiments/_common.sh" \
    || die "Failed to source $PROJECT_ROOT/experiments/_common.sh"

setup_environment || die "setup_environment failed"

mkdir -p "$PROJECT_ROOT/logs/${SLURM_JOB_NAME:-pretrain_crossmae}"

# ============================================================================
# DATA
# ============================================================================
# The dataset dir is symlinked at $PROJECT_ROOT/datasets/fmow-rgb → lustre.
# training expects a CSV with columns: label, image_path
# If train.csv does not exist yet, generate it first with tools/make_fmow_csv.py
# (see SatMAE preprocessing for reference).
# ============================================================================

DATA_DIR="$PROJECT_ROOT/datasets/fmow-rgb"
# CSVs live in datasets/ (NFS home) with absolute image paths, not in the Lustre symlink.
# Generate with: python tools/make_fmow_csv.py \
#     --data_dir /lustre/isaac24/scratch/hijaduno/datasets/fmow/fmow-rgb \
#     --out_dir  datasets/ --absolute
TRAIN_CSV="$PROJECT_ROOT/datasets/fmow_rgb_train.csv"

[ ! -d "$DATA_DIR" ] && die "DATA_DIR not found: $DATA_DIR"
[ ! -f "$TRAIN_CSV" ] && die "train CSV not found: $TRAIN_CSV — run tools/make_fmow_csv.py first"

# ============================================================================
# SWEEP GRID
# Reference: main_pretrain.py --help for full arg list.
#
# Single-valued params become fixed CLI args.
# Space-separated values create a sweep dimension run sequentially
# (parallel -j 1) within this SLURM job.
# ============================================================================
# shellcheck disable=SC2034
declare -A params

params=(
    # --- Data
    [train_path]="$TRAIN_CSV"
    [dataset_type]="fmow_rgb"
    [val_img_path]="$PROJECT_ROOT/images/"

    # --- Model
    [model]="mae_vit_base"
    # Attention choices: scaled_dot_product | linformer | orthoformer | nystrom | fourier_mix | local | shunted
    [attn_name]="scaled_dot_product"

    # --- Loss: mse | mae | l1 | l2 | bce | ssim | ms_ssim | mse_ssim | mse_ms_ssim
    [loss]="mse"

    # --- Image / patch
    [input_size]="128"
    [patch_size]="16"
    [mask_ratio]="0.75"

    # --- Training
    [batch_size]="512"
    [epochs]="400"
    [warmup_epochs]="40"
    [accum_iter]="1"
    [weight_decay]="0.05"

    # --- LR
    [blr]="0.00005"

    # --- System
    [num_workers]="${SLURM_CPUS_PER_GPU:-16}"

    # --- Output
    [output_dir_base]="$SAVE_DIR"

    # --- Logging
    [wandb_project]="crossmae_pretrain"

    # --- Seed sweep: add more seeds to run multiple runs in one job
    [seed]="0"
)

# ============================================================================
# BUILD AND SUMMARIZE
# ============================================================================

expand_params_for_parallel
print_summary
countdown 5

# ============================================================================
# LAUNCH
# ============================================================================
print_delim "## START"

set -x

# shellcheck disable=SC2086  # FIXED_ARGS and SWEEP_* need word splitting
parallel -j "$PARALLEL_JOBS" --delay 10 --verbose \
    python3 "$PROJECT_ROOT/main_pretrain.py" \
    --use_xformers \
    --pin_mem \
    $FIXED_ARGS \
    $SWEEP_PLACEHOLDERS \
    $SWEEP_VALUES

set +x

print_delim "## DONE"
