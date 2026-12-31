#!/bin/bash
# =============================================================================
# TAGLISH TRAINING-SIZE experiments (RQ2 learning curve).
# Slurm job array: 3 pivots x 4 sizes x 1 seed = 12 runs, at most 4 at once.
#
#   pivot none : fresh LoRA trained on Taglish only
#   pivot en   : continue the English stage-1 adapter on Taglish
#   pivot hing : continue the Hinglish stage-1 adapter on Taglish
#
# Requires the finished stage-1 runs (cross and en_cross) in results/cross/.
#
# Submit FROM THE REPOSITORY ROOT (after creating config.env, see README):
#   sbatch -A <project_id> -M <cluster> slurm/run_taglish_size.sh
#
# Pilot first (run on a GPU node; tiny data, checks that everything runs):
#   python -u src/train_taglish_size.py --pivot hing --size 100 --pilot \
#       --init_adapter results/cross/sealion_cross/adapter --out_dir results/tag_size_pilot
# Reproduction check: run --pivot hing --size 1800 --seed 42 and compare the test
# accuracy with the earlier sequential run. The size-1800 subset is class-balanced,
# so it can differ slightly from the run that used all usable rows.
# =============================================================================

#SBATCH -J tag_size
#SBATCH -t 04:00:00                 # maximum run time per task (HH:MM:SS)
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G                   # change if needed
#SBATCH -p gpu
#SBATCH --gpus=h100:1
#SBATCH --array=0-11%4              # update the range if you change the lists below
# logs/ must exist before you submit.
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
# For e-mail notifications, add at submission:
#   --mail-type=END,FAIL --mail-user=<address>

set -eo pipefail

# --- Locate the repository ---------------------------------------------------
# SLURM runs a copy of this script from a spool folder, so $0 cannot be used.
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$REPO_DIR/src/train_taglish_size.py" ]]; then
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
OUT_DIR="$RESULTS_DIR/tag_size"                      # results of this job
CROSS_RES_DIR="${CROSS_RES_DIR:-$RESULTS_DIR/cross}" # holds the finished stage-1 runs
HF_CACHE_DIR="${HF_CACHE_DIR:-$REPO_DIR/hf_cache}"   # Hugging Face cache
SEALION_ID="${SEALION_ID:-aisingapore/Llama-SEA-LION-v3-8B-IT}"
LLAMA_DIR="${LLAMA_DIR:-}"                          # only needed if MODEL=llama31

# --- Experiment settings -----------------------------------------------------
MODEL=sealion
# The LoRA rank comes from the stage-1 adapter, so there is no --lora_r here.
LR=1e-4
EPOCHS=6
TRAIN_BS=4
GRAD_ACCUM=4
EVAL_BS=16
PIVOTS=(none en hing)
SIZES=(100 200 500 1000)            # 0 and the full 1800 exist from earlier runs
SEEDS=(42)                          # to add e.g. 43 44, also set --array=0-35%4

HING_ADAPTER="$CROSS_RES_DIR/${MODEL}_cross/adapter"      # stage 1 = Hinglish
EN_ADAPTER="$CROSS_RES_DIR/${MODEL}_en_cross/adapter"     # stage 1 = English
for d in "$HING_ADAPTER" "$EN_ADAPTER"; do
    [[ -f "$d/adapter_config.json" ]] || { echo "ERROR: no adapter in $d" >&2; exit 1; }
done

case "$MODEL" in
    sealion) MPATH="$SEALION_ID" ;;
    llama31) MPATH="${LLAMA_DIR:?Set LLAMA_DIR in config.env}" ;;
    *)       echo "ERROR: unknown MODEL $MODEL" >&2; exit 1 ;;
esac

# --- Map the array task ID to (pivot, size, seed) ----------------------------
NP=${#PIVOTS[@]}; NS=${#SIZES[@]}; NSEED=${#SEEDS[@]}
TOTAL=$((NP * NS * NSEED))
ID=${SLURM_ARRAY_TASK_ID:-0}
if [ "$ID" -ge "$TOTAL" ]; then echo "Array index $ID >= $TOTAL combinations, nothing to do"; exit 0; fi
PIVOT=${PIVOTS[$((ID % NP))]}
SIZE=${SIZES[$(((ID / NP) % NS))]}
SEED=${SEEDS[$((ID / (NP * NS)))]}

# pivot none: fresh LoRA with the same configuration as the stage-1 adapters
case "$PIVOT" in
    none) ADAPTER_ARGS=(--lora_config_from "$HING_ADAPTER") ;;
    hing) ADAPTER_ARGS=(--init_adapter "$HING_ADAPTER") ;;
    en)   ADAPTER_ARGS=(--init_adapter "$EN_ADAPTER") ;;
esac

echo "Job ${SLURM_JOB_ID:-local} task ${ID}/${TOTAL}: pivot=$PIVOT size=$SIZE seed=$SEED on $(hostname), $(date)"

# --- Environment -------------------------------------------------------------
module load Python/3.11.3-GCCcore-12.3.0
source "$VENV_DIR/bin/activate"
export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$REPO_DIR"

# --- Run ---------------------------------------------------------------------
python -u src/train_taglish_size.py --model "$MODEL" --model_path "$MPATH" \
    --pivot "$PIVOT" --size "$SIZE" --seed "$SEED" "${ADAPTER_ARGS[@]}" \
    --data_dir "$DATA_DIR" --out_dir "$OUT_DIR" \
    --train_bs "$TRAIN_BS" --grad_accum "$GRAD_ACCUM" --eval_bs "$EVAL_BS" \
    --lr "$LR" --epochs "$EPOCHS" --also_hinglish --skip_done

echo "Finished $(date)"
