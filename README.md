# Code-Mixed Sentiment Classification: Transfer to Taglish with LoRA

This repository contains the code for studying how well large language models
classify the sentiment (negative, neutral, positive) of code-mixed text, and how
knowledge from higher-resource varieties (English, Hinglish) transfers to Taglish.


## Models

| Key (`--model`) | Model |
|---|---|
| `sealion` | `aisingapore/Llama-SEA-LION-v3-8B-IT` |
| `llama31` | Llama 3.1 8B Instruct (gated) |

Model weights are not included. Follow each model's licence.

## Experimental design

Zero-shot evaluation is followed by three kinds of LoRA fine-tuning.

| Stage | Training data | Test data | Experiment name | Job script |
|---|---|---|---|---|
| 1. Zero-shot baseline | none | Taglish, Hinglish | `zeroshot` | `full_job.sh` |
| 2. Target upper bound | Taglish (1,800) | Taglish, Hinglish | `indomain` | `full_job.sh` |
| 3. Cross-variety transfer | Hinglish (9,000) | Taglish, Hinglish | `cross` | `full_job.sh` |
| 3. Cross-variety transfer | English (9,000) | Taglish, Hinglish | `en_cross` | `full_job.sh` |
| 4. Sequential adaptation, full data | stage 3 adapter, then all Taglish | Taglish | `seq_cross`, `seq_en` | `lora_sq.sh` |
| 4. Sequential adaptation, subsets | stage 3 adapter, then Taglish subset | Taglish, Hinglish | pivot `hing`, `en` | `run_taglish_size.sh` |

- **Stage 1** measures performance without any parameter updates.
- **Stage 2** is the reference for training directly on the target variety.
  Hyperparameters are selected here and reused in stages 3 and 4.
- **Stage 3** tests source adapters on Taglish, which they have not seen in
  training. Hinglish is included as a contrastive benchmark.
- **Stage 4** continues training the stage 3 adapters on Taglish.

### Training-size curve
`run_taglish_size.sh` trains on 100, 200, 500 and 1,000 Taglish examples with
`sealion` and seed 42. The subsets are class-balanced, nested, and identical
across three starting points:

| Pivot | Starting point |
|---|---|
| `none` | new LoRA adapter (Taglish only) |
| `hing` | Hinglish adapter from stage 3 |
| `en` | English adapter from stage 3 |

The curve's end points come from other runs: size 0 from stage 3, and the full
set from stages 2 and 4.

## Method

- **Prediction:** each text is placed in a fixed instruction prompt. The class
  is chosen from the next-token scores of the three label words; no free text
  is generated.
- **Model loading:** 4-bit (NF4) quantisation.
- **LoRA:** rank 32, alpha 64, dropout 0.05, applied to `q_proj`, `k_proj`,
  `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`.
- **Training:** AdamW, learning rate 1e-4, 6 epochs, batch size 4 with 4
  gradient accumulation steps, linear schedule with 5% warm-up, seed 42.
- **Input length:** texts are truncated to 200 tokens.
- **Model selection:** the epoch with the best validation macro-F1 is kept.
  Stage 3 uses source-language validation data; stages 2 and 4 use Taglish.
- **Metrics:** accuracy, macro-F1, per-class F1 and confusion matrix.

### Hyperparameter selection
Both searches use Taglish validation macro-F1 with each model:

| Search | Values | Held fixed | Script |
|---|---|---|---|
| Learning rate | 5e-5, 1e-4, 2e-4 | rank 16 | `ft_indomain_lr.sh` |
| LoRA rank | 8, 16, 32 | learning rate 1e-4 | `ft_indomain_rank.sh` (8, 32) |

## Repository layout

```
src/
  sc_llm_eval.py         stages 1-3
  sc_llm_eval_sq.py      stage 4, full Taglish data
  train_taglish_size.py  training-size curve
slurm/                   SLURM job scripts
data/                    data instructions
logs/                    job logs
results/                 created by the jobs
config.example.env       template for local paths
```

## Setup

The experiments were run on UPPMAX with Python 3.11.3 and an NVIDIA H100 GPU.

1. Install the dependencies:
   `poetry config virtualenvs.in-project true && poetry install`
2. On a login node, download SEA-LION into `hf_cache/` (or your `HF_CACHE_DIR`)
   and Llama into a local folder. Compute jobs run offline.
3. Raw data can be drawn as described in [data/README.md](data/README.md) and with the notebook code, the resampled split-data are available in data/splits_data/*.
4. Run `cp config.example.env config.env`, then set `LLAMA_DIR`.

## Running the experiments

Submit all jobs from the repository root:

```bash
sbatch -A <project_id> -M <cluster> slurm/<script>.sh
```

| Order | Script | Purpose | Output |
|---|---|---|---|
| 1 | `job_pilot.sh` | quick end-to-end test | `results/` |
| 2 | `ft_indomain_lr.sh` | learning-rate search | `results/lora/` |
| 3 | `ft_indomain_rank.sh` | LoRA-rank search | `results/lora/` |
| 4 | `full_job.sh` | stages 1-3 | `results/cross/` |
| 5 | `lora_sq.sh` | stage 4, full data | `results/lora_sq/` |
| 6 | `run_taglish_size.sh` | training-size curve | `results/tag_size/` |

Scripts 5 and 6 need the adapters produced by script 4.

## Outputs

Each run folder contains `summary.json`, `metrics_<test set>.json` and
`preds_<test set>.csv`. Runs with training also save the LoRA adapter in
`adapter/`.

## Data

See [data/README.md](data/README.md) for file names and format. Splits_data are ready in this repository for reproducible work.

## Licence
