#!/bin/bash
# SLURM job: train the CovariateDGD model non-interactively on a cluster.
#
# Runs setup_train_covar.ipynb via `jupyter nbconvert --execute` rather than a
# separate .py script, since the notebook is the single source of truth for
# the training pipeline (nbconvert is already a project dependency).
#
# Usage:
#   1. Edit the hyperparameter cell in setup_train_covar.ipynb for the full
#      run first (nepochs, is_plot=False, wandb_log if desired).
#   2. Adjust the #SBATCH lines and the conda activation path below for your
#      cluster.
#   3. sbatch scripts/train_covar.slurm

#SBATCH --job-name=midgd_covar_train
#SBATCH --partition=gpu          # <-- your cluster's GPU partition name
#SBATCH --gres=gpu:1             # <-- drop this line entirely for a CPU-only run
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_covar_%j.log
#SBATCH --error=logs/train_covar_%j.log

set -euo pipefail

mkdir -p logs models

# --- environment ---
# Adjust to your cluster's conda install path and env name (from requirement.txt)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate midgd

# --- sanity check: confirm a CUDA build of torch is actually installed here ---
# A CPU/MPS-only build (as on a laptop) will silently fall back to CPU and be
# far slower on the full TCGA+GTEx+PSCSR cohort - reinstall torch with a CUDA
# build matching this cluster's CUDA version if this prints False.
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# --- data: build the harmonized cohort here if it wasn't copied over already ---
# python scripts/prepare_covar_data.py

# --- run the training notebook non-interactively ---
# --inplace embeds stdout (loss curves, print output) back into the .ipynb so
# it doubles as a run log; --ExecutePreprocessor.timeout=-1 disables the
# per-cell execution timeout (a training cell can run for hours).
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    setup_train_covar.ipynb

echo "Done. Checkpoint at models/midgd_covar.pt"
