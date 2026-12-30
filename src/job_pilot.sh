#!/bin/bash
# =============================================================================
# PILOT: quick end-to-end test of the pipeline
# (model loading, zero-shot evaluation, LoRA training, adapter saving).
#
# Developed on the UPPMAX cluster (SLURM). Submit FROM THE REPOSITORY ROOT:
#
#   cp config.example.env config.env        # once, then edit config.env
#   sbatch -A <project_id> -M <cluster> slurm/job_pilot.sh
#
# The project ID and cluster are given on the command line, so that no
# account details are stored in the repository.
# =============================================================================

#SBATCH -J sc_pilot
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -p gpu
#SBATCH --gpus=h100:1
# Log paths are relative to the submission directory. SLURM does not create
# missing folders, so logs/ must exist before you submit.
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# For e-mail notifications, add at submission:
#   --mail-type=END,FAIL --mail-user=<address>

set -eo pipefail

# --- Locate the repository ---------------------------------------------------
# SLURM runs a copy of this script from a spool folder, so $0 cannot be used.
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$REPO_DIR/src/sc_llm_eval.py" ]]; then
    echo "ERROR: submit this job from the repository root." >&2
    exit 1
fi

# --- Site-specific settings --------------------------------------------------
# config.env is listed in .gitignore and is never committed.
if [[ -f "$REPO_DIR/config.env" ]]; then
    source "$REPO_DIR/config.env"
fi

# Defaults are inside the repository; override any of them in config.env.
VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"              # Poetry virtual environment
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/data_splits}"   # input CSV files
OUT_DIR="${OUT_DIR:-$REPO_DIR/results}"              # results are written here
HF_CACHE_DIR="${HF_CACHE_DIR:-$REPO_DIR/hf_cache}"   # Hugging Face cache

# Models. SEA-LION is loaded by repo ID from the cache (download it beforehand).
# Llama is a gated model and is loaded from a local folder.
SEALION_ID="${SEALION_ID:-aisingapore/Llama-SEA-LION-v3-8B-IT}"
LLAMA_DIR="${LLAMA_DIR:?Set LLAMA_DIR in config.env (local Llama model folder)}"

# --- Environment -------------------------------------------------------------
module load Python/3.11.3-GCCcore-12.3.0
source "$VENV_DIR/bin/activate"

export HF_HOME="$HF_CACHE_DIR"
# Offline mode: models must already be on disk (fetch them on the login node).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

# --- Pilot runs --------------------------------------------------------------
# --pilot uses 50-item test sets; the LoRA pilot trains on 64 rows for 1 epoch.
# For each model: one zero-shot run (tests inference) and one "cross" run
# (tests LoRA training and adapter saving).
for spec in "sealion:$SEALION_ID" "llama31:$LLAMA_DIR"; do
    MODEL=${spec%%:*}    # short name, text before the first ":"
    MPATH=${spec#*:}     # repo ID or path, text after the first ":"
    for EXP in zeroshot cross; do
        python -u src/sc_llm_eval.py --model "$MODEL" --model_path "$MPATH" \
            --exp "$EXP" --pilot --data_dir "$DATA_DIR" --out_dir "$OUT_DIR"
    done
done
