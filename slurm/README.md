# Code-mixed sentiment classification with LLMs

Zero-shot and QLoRA experiments on Hinglish and Taglish sentiment classification.

TODO: paper title, authors and citation.

## Models
- `aisingapore/Llama-SEA-LION-v3-8B-IT` (`--model sealion`)
- Llama 3.1 8B Instruct, gated (`--model llama31`)

Model weights are not included. Follow each model's licence.

## Repository layout
    src/      Python code
    slurm/    SLURM job scripts
    data/     data instructions (see data/README.md)
    logs/     job logs
    results/  created by the jobs

## Setup
The jobs were run on UPPMAX with Python 3.11.3 and one H100 GPU.

1. `poetry config virtualenvs.in-project true && poetry install`
2. On a login node, download SEA-LION into `hf_cache/` (or your `HF_CACHE_DIR`)
   and Llama into a local folder. Compute jobs run offline.
3. Add the data (see `data/README.md`).
4. `cp config.example.env config.env`, then set `LLAMA_DIR`.

## Running
Submit from the repository root:

    sbatch -A <project_id> -M <cluster> slurm/<script>.sh

| Order | Script | Purpose | Output |
|---|---|---|---|
| 1 | `job_pilot.sh` | quick end-to-end test | `results/` |
| 2 | `ft_indomain_lr.sh` | learning-rate tuning | `results/lora/` |
| 3 | `ft_indomain_rank.sh` | LoRA-rank tuning | `results/lora/` |
| 4 | `full_job.sh` | zeroshot, cross, indomain, en_cross | `results/cross/` |
| 5 | `lora_sq.sh` | sequential training on Taglish | `results/lora_sq/` |
| 6 | `run_taglish_size.sh` | Taglish training-size curve | `results/tag_size/` |

Scripts 5 and 6 need the adapters produced by script 4.

## Main settings
Learning rate 1e-4, 6 epochs, LoRA rank 32, batch size 4 with 4 gradient
accumulation steps, 4-bit loading, seed 42. The best epoch is selected by
validation macro-F1.

## Licence
TODO
