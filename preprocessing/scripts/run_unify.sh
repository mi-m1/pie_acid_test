#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu,gpu-h100-nvl,gpu-h100
#SBATCH --mem=40GB
#SBATCH --qos=gpu
#SBATCH --job-name=unify
#SBATCH --time=02:00:00                
#SBATCH -o preprocessing/scripts/logs/unify.out
#SBATCH --output=preprocessing/scripts/logs/run_unify_%j.out



set -euo pipefail

# Submit this job from the repo root, e.g.:
#   sbatch preprocessing/scripts/run_paraphrases.sh
# SLURM sets SLURM_SUBMIT_DIR to that directory; fall back to $PWD for a plain
# `bash run_paraphrases.sh` invocation.
PROJECT="${SLURM_SUBMIT_DIR:-$PWD}"
SCRIPT="$PROJECT/preprocessing/src/2_unify_formats.py"

# --- environment -----------------------------------------------------------
# Conda env is machine-specific; override with CONDA_ENV=... before sbatch.
CONDA_ENV="${CONDA_ENV:-/mnt/parscratch/users/acq22zm/anaconda/.envs/idioms_acquisition}"
module load Anaconda3/2022.10
source activate "$CONDA_ENV"

export HF_HOME=/mnt/parscratch/users/acq22zm/.cache


# --- run -------------------------------------------------------------------
# the .py filename starts with a digit, so run it as a file path (not -m import)
python "$SCRIPT"
