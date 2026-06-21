#!/bin/bash
#SBATCH --job-name=paraphrases
#SBATCH --partition=sheffield          
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=02:00:00                
#SBATCH --output=/mnt/parscratch/users/acq22zm/valeria_book_chapter/preprocessing/scripts/logs/run_paraphrases_%j.out

# 3_paraphrases.py does OpenAI API calls + local WordNet lookups: no GPU/CUDA needed.

set -euo pipefail

PROJECT=/mnt/parscratch/users/acq22zm/valeria_book_chapter
SCRIPT="$PROJECT/preprocessing/src/3_paraphrases.py"

# --- environment -----------------------------------------------------------
module load Anaconda3/2022.10
source activate /mnt/parscratch/users/acq22zm/anaconda/.envs/idioms_acquisition
export OPENAI_API_KEY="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"

# --- secrets ---------------------------------------------------------------
# Provide the key WITHOUT hardcoding it here. Either:
#   export OPENAI_API_KEY=... before `sbatch` (inherited by default), or
#   put `export OPENAI_API_KEY=...` in ~/.openai_env (chmod 600).
[[ -f "$HOME/.openai_env" ]] && source "$HOME/.openai_env"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set — export it or add it to ~/.openai_env}"

# --- run -------------------------------------------------------------------
# the .py filename starts with a digit, so run it as a file path (not -m import)
python "$SCRIPT"
