#!/bin/bash
# =============================================================================
# SEQUENTIAL (stage 2) training on Taglish. Slurm job array: 4 independent tasks.
#
#   task 0: sealion  hinglish -> taglish      task 2: llama31  hinglish -> taglish
#   task 1: sealion  english  -> taglish      task 3: llama31  english  -> taglish
#
# Requires the finished cross and en_cross runs of slurm/full_job.sh.
# Stage-2 settings match the indomain (Taglish-only) runs, for a fair comparison.
#
# Submit FROM THE REPOSITORY ROOT (after creating config.env, see README):
#   sbatch -A <project_id> -M <cluster> slurm/lora_sq.sh
# Submit a subset:
#   sbatch -A <project_id> -M <cluster> --array=0,2 slurm/lora_sq.sh
# =============================================================================

#SBATCH -J lora_sq
#SBATCH -t 10:00:00                 # maximum run time per task (HH:MM:SS)
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -p gpu
#SBATCH --gpus=h100:1
#SBATCH --array=0-3
# logs/ must exist before you submit.
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
# For e-mail notifications, add at submission:
#   --mail-type=END,FAIL --mail-user=<address>

set -eo pipefail

# --- Locate the repository ---------------------------------------------------
# SLURM runs a copy of this script from a spool folder, so $0 cannot be used.
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$REPO_DIR/src/sc_llm_eval_sq.py" ]]; then
    echo "ERROR: submit this job from the repository root." >&2
    exit 1
fi

# --- Site-specific settings (config.env is not committed) --------------------
if [[ -f "$REPO_DIR/config.env" ]]; then
    source "$REPO_DIR/config.env"
fi

VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"              # Poetry virtual environment
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/data_splits}"   # input CSV files
RESULTS_DIR="${OUT_DIR:-$REPO_DIR/results}"
CROSS_RES_DIR="${CROSS_RES_DIR:-$RESULTS_DIR/cross}" # main (stage-1) runs
HF_CACHE_DIR="${HF_CACHE_DIR:-$REPO_DIR/hf_cache}"   # Hugging Face cache
SEALION_ID="${SEALION_ID:-aisingapore/Llama-SEA-LION-v3-8B-IT}"
LLAMA_DIR="${LLAMA_DIR:?Set LLAMA_DIR in config.env (local Llama model folder)}"

# --- Hyperparameters ---------------------------------------------------------
# The LoRA rank comes from the stage-1 adapter, so there is no --lora_r here.
LR=1e-4
EPOCHS=6
TRAIN_BS=4
GRAD_ACCUM=4
EVAL_BS=16

# --- Map the array task ID to (model, experiment) ----------------------------
TASK=${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch as a job array}
MODELS=(sealion sealion llama31 llama31)
KINDS=(seq_cross seq_en seq_cross seq_en)
MODEL=${MODELS[$TASK]}
KIND=${KINDS[$TASK]}

case "$MODEL" in
    sealion) MPATH="$SEALION_ID" ;;
    llama31) MPATH="$LLAMA_DIR" ;;
esac
case "$KIND" in
    seq_cross) ADAPTER="$CROSS_RES_DIR/${MODEL}_cross/adapter" ;;
    seq_en)    ADAPTER="$CROSS_RES_DIR/${MODEL}_en_cross/adapter" ;;
esac
echo "Task $TASK -> model=$MODEL exp=$KIND adapter=$ADAPTER"
[[ -f "$ADAPTER/adapter_config.json" ]] || { echo "Stage-1 adapter not found: $ADAPTER" >&2; exit 1; }

# --- Environment -------------------------------------------------------------
module load Python/3.11.3-GCCcore-12.3.0
source "$VENV_DIR/bin/activate"
export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$REPO_DIR"

nvidia-smi
# Stop at once if no GPU is visible.
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"

# --- Run ---------------------------------------------------------------------
python -u src/sc_llm_eval_sq.py --model "$MODEL" --model_path "$MPATH" --exp "$KIND" \
    --init_adapter "$ADAPTER" \
    --data_dir "$DATA_DIR" --out_dir "$RESULTS_DIR/lora_sq" \
    --lr "$LR" --epochs "$EPOCHS" \
    --train_bs "$TRAIN_BS" --grad_accum "$GRAD_ACCUM" --eval_bs "$EVAL_BS" --skip_done
