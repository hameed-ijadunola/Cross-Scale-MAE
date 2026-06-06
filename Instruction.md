# Setup Instructions — Cross-Scale MAE

NeurIPS 2023 · [Paper](https://openreview.net/forum?id=5oEVdOd6TV) · [Original README](README.md)

These instructions cover a **fresh clone** of this repo on UTK ISAAC (SLURM + Lustre scratch).  
Adjust paths in the **bold** placeholders to match your account.

---

## 1. Clone the Repository

```bash
git clone <repo-url> ~/Documents/Cross-Scale-MAE
cd ~/Documents/Cross-Scale-MAE
git checkout revamp/slurm-experiments   # branch with SLURM scripts & tools
```

---

## 2. Create the Conda Environment

The repo ships `env.yml` (Python 3.10, PyTorch 2.0, xformers 0.0.19, CUDA 11.7).

### On UTK ISAAC (module-managed Anaconda)

```bash
source /sw/isaac/applications/anaconda3/2021.05/rhel8_gcc10.2.0/anaconda3-2021.05/etc/profile.d/conda.sh
conda env create -f env.yml
conda activate crossmae
```

The `experiments/_common.sh` helper sources this exact path at job launch, so the
path must match or you must update `_CONDA_SH` in that file.

### On another machine (standard conda/mamba)

```bash
conda env create -f env.yml          # conda
# or
mamba env create -f env.yml          # faster
conda activate crossmae
```

If the pinned CUDA packages in `env.yml` don't match your driver, install
PyTorch separately following [pytorch.org](https://pytorch.org) and then
`pip install xformers timm==0.4.12 wandb rasterio`.

### Verify

```bash
python -c "import torch, xformers, timm, wandb; print('OK', torch.__version__, torch.cuda.is_available())"
```

---

## 3. Fix the Missing Model Imports (already patched on this branch)

The original single-commit publish omitted four model files
(`models_mae_cross.py`, `models_mae_crossv2.py`, `models_mae_shunted.py`,
`models_mae_shunted_cross.py`). On a **fresh clone of `main`**, the bare
`from .models_mae_cross import *` lines in `models_mae/__init__.py` will crash
every training run at import time.

**This branch already applies the fix** (try/except wrappers). If you ever
re-base onto upstream `main`, re-apply it:

```python
# models_mae/__init__.py  — replace the four bare imports with:
try:
    from .models_mae_cross import *
except ModuleNotFoundError:
    pass

try:
    from .models_mae_crossv2 import *
except ModuleNotFoundError:
    pass

try:
    from .models_mae_shunted import *
except ModuleNotFoundError:
    pass

try:
    from .models_mae_shunted_cross import *
except ModuleNotFoundError:
    pass
```

Verify the import works:

```bash
python -c "import models_mae; print('OK —', [k for k in dir(models_mae) if k.startswith('mae')])"
```

Expected output lists 18 model factory names beginning with `mae_vit_base`, etc.

> **Note:** Factory functions `mae_vit_base_cross`, `mae_vit_base_crossV2`, and
> all shunted-cross variants will `NameError` at *instantiation* time because the
> underlying class definitions are in the missing files. Only `mae_vit_base` and
> the `MsLd*` variants are fully usable without those files.

---

## 4. Dataset — fMoW-RGB

### 4a. Locate the Data

The dataset lives on Lustre scratch (not NFS home):

```
/lustre/isaac24/scratch/**<your-account>**/datasets/fmow/fmow-rgb/
    train/<category>/<instance>/<instance>_N_rgb.jpg
    val/<category>/<instance>/<instance>_N_rgb.jpg
```

62 categories, ~500 k training images total.

### 4b. Create a Symlink into the Repo (optional but keeps paths clean)

```bash
mkdir -p datasets
ln -s /lustre/isaac24/scratch/**<your-account>**/datasets/fmow/fmow-rgb datasets/fmow-rgb
ln -s /lustre/isaac24/scratch/**<your-account>**/datasets/fmow/fmow-sentinel datasets/fmow-sentinel
```

The experiment scripts expect `$PROJECT_ROOT/datasets/fmow-rgb` to exist.

### 4c. Generate the CSV Index Files

The data loader (`util/datasets.py`) reads a CSV with columns `label, image_path`.
Generate them with the bundled tool, writing CSVs to NFS home (fast I/O for
metadata) with absolute Lustre paths (so they resolve regardless of working dir):

```bash
python tools/make_fmow_csv.py \
    --data_dir /lustre/isaac24/scratch/**<your-account>**/datasets/fmow/fmow-rgb \
    --out_dir  datasets/ \
    --absolute
```

This produces `datasets/fmow_rgb_train.csv` and `datasets/fmow_rgb_val.csv`.  
The scan uses `find` under the hood, so it completes in minutes even on Lustre.

> **Important — Lustre inode quota:** ISAAC Lustre enforces a *file-count* quota
> (not just a size quota). If you see `OSError: [Errno 122] Disk quota exceeded`
> while writing files to scratch, you have hit the inode limit, not the byte limit.
> Diagnose with `lfs quota -u $USER /lustre/isaac24/scratch/`. Free inodes by
> deleting old checkpoint directories or `__pycache__` trees. Writing CSVs to
> NFS home (`datasets/` in the repo) sidesteps this issue entirely.

CSVs are in `.gitignore` (`*.csv`) and should not be committed.

---

## 5. Pretrained Checkpoints (for Fine-tuning Only)

Pretraining from scratch does **not** require these. For fine-tuning, download
the weights published by the original authors and place them in `weights/`:

| Architecture | Epochs | MD5 |
|---|---|---|
| ViT-Base | 400 | `0c33995da85c112d9602f89d5b186bbc` |
| ViT-Large | 400 | `e6e4f58c07bbbc4c4dd63fa26c644dd4` |

Download links are in [README.md](README.md). After downloading, verify:

```bash
md5sum weights/cross_scale_mae_base_pretrain.pth
# should print: 0c33995da85c112d9602f89d5b186bbc
```

`weights/` is in `.gitignore` — do not commit checkpoints.

---

## 6. Directory Layout After Setup

```
Cross-Scale-MAE/
├── datasets/
│   ├── fmow-rgb          -> /lustre/.../fmow-rgb   (symlink)
│   ├── fmow-sentinel     -> /lustre/.../fmow-sentinel (symlink)
│   ├── fmow_rgb_train.csv   (generated, gitignored)
│   └── fmow_rgb_val.csv     (generated, gitignored)
├── experiments/
│   ├── _common.sh        (shared SLURM helpers)
│   ├── pretrain_crossmae.sh
│   └── finetune_crossmae.sh
├── models_mae/           (model definitions)
├── tools/
│   └── make_fmow_csv.py
├── util/                 (datasets, misc, metrics …)
├── weights/              (gitignored — place checkpoints here)
├── logs/                 (gitignored — SLURM stdout goes here)
├── main_pretrain.py
├── main_finetune.py
├── main_linprobe.py
├── env.yml
└── Instruction.md
```

---

## 7. Running Experiments on ISAAC SLURM

Both experiment scripts are self-contained SLURM batch files. They source
`experiments/_common.sh` which handles conda activation, argument building, and
multi-seed sweeps via GNU Parallel.

### 7a. Pretraining

```bash
sbatch experiments/pretrain_crossmae.sh
```

SLURM resources (defined in the script header):
- 1 node · 1 GPU · 16 CPUs · partition `ai-tenn` · up to 3 days

Key hyperparameters (edit `params` dict inside the script to change):

| Parameter | Default | Notes |
|---|---|---|
| `model` | `mae_vit_base` | See `models_mae/__init__.py` for all names |
| `input_size` | 128 | pixels |
| `patch_size` | 16 | must divide `input_size` |
| `batch_size` | 512 | per GPU |
| `epochs` | 400 | |
| `blr` | 5e-5 | base LR; absolute LR = blr × total_batch / 256 |
| `mask_ratio` | 0.75 | fraction of patches masked |
| `attn_name` | `scaled_dot_product` | alternatives: `linformer`, `orthoformer`, `nystrom`, `fourier_mix`, `local` (all require `--use_xformers`) |
| `loss` | `mse` | alternatives: `mae`, `l1`, `ssim`, `ms_ssim`, `mse_ssim`, `mse_ms_ssim` |

Weights land in `weights/pretrain_crossmae/`.

**Sweep:** Set any param value to a space-separated list (e.g., `[seed]="0 1 2"`)
and `_common.sh` will build a GNU Parallel sweep, running one combination per slot.
Set `PARALLEL_JOBS` before `expand_params_for_parallel` to control concurrency.

### 7b. Fine-tuning

Requires a pretrained checkpoint at `weights/cross_scale_mae_base_pretrain.pth`
(see §5). The `val.csv` is used to evaluate after each epoch.

```bash
sbatch experiments/finetune_crossmae.sh
```

Key hyperparameters:

| Parameter | Default | Notes |
|---|---|---|
| `model` | `vit_base_patch8` | must match the pretrain architecture |
| `input_size` | 64 | pixels |
| `patch_size` | 8 | |
| `batch_size` | 512 | |
| `epochs` | 100 | |

Weights land in `weights/finetune_crossmae/`.

### 7c. Monitoring Jobs

```bash
squeue -u $USER                        # running/pending jobs
tail -f logs/pretrain_crossmae/<job_id>.out   # live stdout
scancel <job_id>                       # cancel a job
```

WandB logging is enabled by default (`--wandb_project crossmae_pretrain`).
Set `WANDB_MODE=disabled` in the environment if you want to suppress it.

---

## 8. Running Directly (Without SLURM)

Activate the conda env first, then call the entry point directly:

```bash
conda activate crossmae
python main_pretrain.py \
    --use_xformers \
    --pin_mem \
    --model mae_vit_base \
    --dataset_type fmow_rgb \
    --train_path datasets/fmow_rgb_train.csv \
    --val_img_path images/ \
    --input_size 128 \
    --patch_size 16 \
    --batch_size 64 \
    --epochs 1 \
    --blr 5e-5 \
    --mask_ratio 0.75 \
    --loss mse \
    --attn_name scaled_dot_product \
    --num_workers 4 \
    --output_dir_base weights/debug_pretrain \
    --wandb_project crossmae_pretrain \
    --seed 0
```

On machines without conda activation (e.g., inside another shell or CI), invoke
the env Python directly:

```bash
/path/to/envs/crossmae/bin/python main_pretrain.py ...
```

---

## 9. Available Model Architectures

The following factory names can be passed to `--model`:

| Name | Architecture | Notes |
|---|---|---|
| `mae_vit_base` | ViT-Base (768-dim, 12 layers) | Baseline; fully supported |
| `mae_vit_large` | ViT-Large (1024-dim, 24 layers) | Baseline; fully supported |
| `mae_vit_huge` | ViT-Huge (1280-dim, 32 layers) | Baseline; fully supported |
| `mae_vit_base_MsLd` | Multi-Scale, Latent Diffusion | Fully supported |
| `mae_vit_base_MsLdCd` | + Cross-scale Decoder | Fully supported |
| `mae_vit_base_MsLdCe` | + Cross-scale Encoder | Fully supported |
| `mae_vit_base_MsLdLe` | + Lateral Encoder | Fully supported |
| `mae_vit_base_MsLdCeCd` | + CE + CD | Fully supported |
| `mae_vit_base_MsLdLeCd` | + LE + CD | Fully supported |
| `mae_vit_base_cross` | Cross-scale V1 | **NameError** — source file missing |
| `mae_vit_base_crossV2` | Cross-scale V2 | **NameError** — source file missing |
| `mae_vit_*_shunted_*` | Shunted-Transformer variants | **NameError** — source file missing |

The four files that define the cross-scale and shunted classes
(`models_mae_cross.py`, `models_mae_crossv2.py`, `models_mae_shunted.py`,
`models_mae_shunted_cross.py`) were not included in the original code release.
If you need them, contact the paper authors.

---

## 10. Known Issues

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'models_mae.models_mae_cross'` | Bare import on a clean `main` branch | Apply the try/except patch in §3; this branch already has it |
| `OSError: [Errno 122] Disk quota exceeded` on Lustre | Inode (file-count) quota, not bytes | Delete stale files/dirs on scratch; write CSVs to NFS home |
| `FairScale or torch distributed not available, MixtureOfExperts will not be exposed` | Non-fatal timm/fairscale warning | Safe to ignore |
| `conda: command not found` in SLURM jobs | System conda not sourced | `_common.sh` sources `/sw/isaac/applications/anaconda3/.../conda.sh`; verify the path is correct for your cluster |
| WandB hangs at startup | No network or no WandB API key | Run `wandb login` once, or set `WANDB_MODE=disabled` |
