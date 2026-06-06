#!/bin/bash
#SBATCH -A isaac-utk0256
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-gpu=16
#SBATCH --qos=ai-tenn
#SBATCH --partition=ai-tenn
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x/%j.out

die() { echo "FATAL: $*" >&2; return 1 2>/dev/null || exit 1; }

_start_dir="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}"
command -v git >/dev/null 2>&1 || die "git not on PATH"

PROJECT_ROOT="$(git -C "$_start_dir" rev-parse --show-toplevel 2>/dev/null)" \
    || die "Cannot find git repo root from: $_start_dir"

source "$PROJECT_ROOT/experiments/_common.sh" \
    || die "Failed to source $PROJECT_ROOT/experiments/_common.sh"

setup_environment || die "setup_environment failed"

mkdir -p "$PROJECT_ROOT/logs/${SLURM_JOB_NAME:-finetune_crossmae}"

# ============================================================================
# DATA
# ============================================================================
# Same CSV requirements as pretrain — label,image_path columns.
# val.csv is used for evaluation after each epoch.
# ============================================================================

DATA_DIR="$PROJECT_ROOT/datasets/fmow-rgb"
# CSVs live in datasets/ (NFS home) with absolute image paths, not in the Lustre symlink.
# Generate with: python tools/make_fmow_csv.py \
#     --data_dir /lustre/isaac24/scratch/hijaduno/datasets/fmow/fmow-rgb \
#     --out_dir  datasets/ --absolute
TRAIN_CSV="$PROJECT_ROOT/datasets/fmow_rgb_train.csv"
VAL_CSV="$PROJECT_ROOT/datasets/fmow_rgb_val.csv"

[ ! -d "$DATA_DIR" ] && die "DATA_DIR not found: $DATA_DIR"
[ ! -f "$TRAIN_CSV" ] && die "train CSV not found: $TRAIN_CSV — run tools/make_fmow_csv.py first"
[ ! -f "$VAL_CSV"   ] && die "val CSV not found: $VAL_CSV — run tools/make_fmow_csv.py first"

# ============================================================================
# PRETRAINED CHECKPOINT
# Download from README links and place in weights/, or point to your own run.
# Base  (400 ep): weights/cross_scale_mae_base_pretrain.pth   MD5: 0c33995da85c112d9602f89d5b186bbc
# Large (400 ep): weights/cross_scale_mae_large_pretrain.pth  MD5: e6e4f58c07bbbc4c4dd63fa26c644dd4
# ============================================================================

PRE_CHECKPOINT="$PROJECT_ROOT/weights/cross_scale_mae_base_pretrain.pth"
[ ! -f "$PRE_CHECKPOINT" ] && die "Pretrained checkpoint not found: $PRE_CHECKPOINT"

# ============================================================================
# SWEEP GRID
# Reference: main_finetune.py --help for full arg list.
# ============================================================================
# shellcheck disable=SC2034
declare -A params

params=(
    # --- Data
    [train_path]="$TRAIN_CSV"
    [test_path]="$VAL_CSV"
    [dataset_type]="rgb"

    # --- Model
    # Must match the architecture used during pretraining.
    # vit_base_patch8 / vit_large_patch8 — patch size must match --patch_size
    [model]="vit_base_patch8"

    # --- Image / patch
    [input_size]="64"
    [patch_size]="8"

    # --- Training
    [batch_size]="512"
    [epochs]="100"
    [accum_iter]="1"

    # --- System
    [num_workers]="${SLURM_CPUS_PER_GPU:-16}"

    # --- Checkpoint
    [finetune]="$PRE_CHECKPOINT"

    # --- Output
    [output_dir_base]="$SAVE_DIR"

    # --- Logging
    [wandb_project]="crossmae_finetune"

    # --- Seed sweep: space-separate for multiple runs in one job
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

# shellcheck disable=SC2086
parallel -j "$PARALLEL_JOBS" --delay 10 --verbose \
    python3 "$PROJECT_ROOT/main_finetune.py" \
    --pin_mem \
    $FIXED_ARGS \
    $SWEEP_PLACEHOLDERS \
    $SWEEP_VALUES

set +x

print_delim "## DONE"
