#!/bin/bash
# =============================================================================
# LoRA-RANK TUNING for the "indomain" experiment (train on Taglish).
# Slurm job array: 2 models x 2 ranks = 4 independent tasks.
#
#   task 0-1: sealion   rank 8, 32
#   task 2-3: llama31   rank 8, 32
#
# Rank 16 (the default) at lr 1e-4 is already covered by the "lr1e-4" runs of
# slurm/ft_indomain_lr.sh.
#
# Submit FROM THE REPOSITORY ROOT (after creating config.env, see README):
#   sbatch -A <project_id> -M <cluster> slurm/ft_indomain_rank.sh
# Resubmitting is safe: finished runs are skipped (--skip_done).
#
# Compare the runs by VALIDATION macro-F1 (not by test scores):
#   grep best_val_macro_f1 results/lora/*_indomain_r*/summary.json \
#        results/lora/*_indomain_lr1e-4/summary.json
# =============================================================================

#SBATCH -J sc_indomain_rank
#SBATCH -t 05:00:00                 # maximum run time per task (HH:MM:SS)
#SBATCH -N 1                        # number of nodes
#SBATCH -n 4                        # number of cores
#SBATCH -p gpu
#SBATCH --gpus=h100:1
#SBATCH --array=0-3
# logs/ must exist before you submit. %x = job name, %A = array job ID, %a = task.
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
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

# --- Site-specific settings (config.env is not committed) --------------------
if [[ -f "$REPO_DIR/config.env" ]]; then
    source "$REPO_DIR/config.env"
fi

VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"              # Poetry virtual environment
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/data_splits}"   # input CSV files
OUT_DIR="${OUT_DIR:-$REPO_DIR/results}/lora"         # results of the LoRA runs
HF_CACHE_DIR="${HF_CACHE_DIR:-$REPO_DIR/hf_cache}"   # Hugging Face cache
SEALION_ID="${SEALION_ID:-aisingapore/Llama-SEA-LION-v3-8B-IT}"
LLAMA_DIR="${LLAMA_DIR:?Set LLAMA_DIR in config.env (local Llama model folder)}"

# --- Hyperparameters (fixed here; only the LoRA rank varies) -----------------
LR=1e-4
EPOCHS=6
TRAIN_BS=4
GRAD_ACCUM=4
EVAL_BS=16
RANKS=(8 32)

# --- Map the array task ID to (model, rank) ----------------------------------
TASK=${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch as a job array}
MODELS=(sealion llama31)
MPATHS=("$SEALION_ID" "$LLAMA_DIR")
MI=$(( TASK / 2 ))                  # integer division: model index
MODEL=${MODELS[$MI]}
MPATH=${MPATHS[$MI]}
R=${RANKS[$(( TASK % 2 ))]}         # remainder: rank index
echo "Task $TASK -> model=$MODEL rank=$R (indomain)"

# --- Environment -------------------------------------------------------------
module load Python/3.11.3-GCCcore-12.3.0
source "$VENV_DIR/bin/activate"
export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$REPO_DIR"

# --- Run ---------------------------------------------------------------------
python -u src/sc_llm_eval.py --model "$MODEL" --model_path "$MPATH" --exp indomain \
    --lr "$LR" --lora_r "$R" --epochs "$EPOCHS" --train_bs "$TRAIN_BS" --grad_accum "$GRAD_ACCUM" \
    --eval_bs "$EVAL_BS" --tag "r$R" --data_dir "$DATA_DIR" --out_dir "$OUT_DIR" --skip_done
