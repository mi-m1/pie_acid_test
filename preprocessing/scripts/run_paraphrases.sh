#!/bin/bash
#SBATCH --job-name=paraphrases
#SBATCH --partition=sheffield          
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=02:00:00                
# Output path is relative to the submission directory (submit from repo root).
#SBATCH --output=preprocessing/scripts/logs/run_paraphrases_%j.out

# 3_paraphrases.py does OpenAI API calls + local WordNet lookups: no GPU/CUDA needed.

set -euo pipefail

# Submit this job from the repo root, e.g.:
#   sbatch preprocessing/scripts/run_paraphrases.sh
# SLURM sets SLURM_SUBMIT_DIR to that directory; fall back to $PWD for a plain
# `bash run_paraphrases.sh` invocation.
PROJECT="${SLURM_SUBMIT_DIR:-$PWD}"
SCRIPT="$PROJECT/preprocessing/src/3_paraphrases.py"

# --- environment -----------------------------------------------------------
# Conda env is machine-specific; override with CONDA_ENV=... before sbatch.
CONDA_ENV="${CONDA_ENV:-/mnt/parscratch/users/acq22zm/anaconda/.envs/idioms_acquisition}"
module load Anaconda3/2022.10
source activate "$CONDA_ENV"

export HF_HOME=/mnt/parscratch/users/acq22zm/.cache

# --- secrets ---------------------------------------------------------------
# Provide the key WITHOUT hardcoding it here. Either:
#   export OPENAI_API_KEY=... before `sbatch` (inherited by default), or
#   put `export OPENAI_API_KEY=...` in ~/.openai_env (chmod 600).
[[ -f "$HOME/.openai_env" ]] && source "$HOME/.openai_env"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set — export it or add it to ~/.openai_env}"

# --- run -------------------------------------------------------------------
# the .py filename starts with a digit, so run it as a file path (not -m import)
python "$SCRIPT"
