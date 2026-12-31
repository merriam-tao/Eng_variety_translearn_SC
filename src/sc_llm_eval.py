#!/usr/bin/env python
"""Code-mixed sentiment classification with LLMs (zero-shot + QLoRA).

Developed on the UPPMAX cluster. Runs fully offline: models and data are read
from disk, so download the models before starting a job.

Paths default to folders inside the repository. Override them with environment
variables (LLAMA_DIR, SEALION_ID, DATA_DIR, OUT_DIR, HF_HOME) or with the
command-line options --model_path, --data_dir and --out_dir.

Experiments (--exp)
-------------------
zeroshot   no training; evaluate on the Hinglish and Taglish test sets
cross      train LoRA on Hinglish, evaluate on both test sets
indomain   train LoRA on Taglish, evaluate on both test sets
en_cross   train LoRA on English, evaluate on both test sets
all        run the four experiments above in turn

Examples (from the repository root)
-----------------------------------
python -u src/sc_llm_eval.py --model sealion --exp zeroshot --pilot
python -u src/sc_llm_eval.py --model llama31 --model_path /path/to/llama --exp cross
python -u src/sc_llm_eval.py --model sealion --exp indomain --lr 1e-4 --tag lr1e-4
"""
import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

# ---- everything offline; must be set BEFORE importing transformers ----
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Repository root (this file is in <root>/src/).
REPO_ROOT = Path(__file__).resolve().parents[1]
# Hugging Face cache: holds the ungated model (SEA-LION) that is loaded by repo id.
# A value already set in the environment (e.g. by the job script) takes priority.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "hf_cache"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from packaging import version
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

# %% [1] Settings ---------------------------------------------------------------
# ============ PATHS: set by environment variable or command line, not by editing ============
# Where each model comes from:
#   llama31 (gated)   -> LOCAL FOLDER with config.json, tokenizer files and *.safetensors shards
#   sealion (ungated) -> Hugging Face REPO ID, resolved from the offline cache in HF_HOME
MODEL_SOURCES = {
    "llama31": os.environ.get("LLAMA_DIR"),      # no default: the location differs per user
    "sealion": os.environ.get("SEALION_ID", "aisingapore/Llama-SEA-LION-v3-8B-IT"),
}
# Folder with hinglish_train.csv, taglish_test.csv, *_pilot.csv, ... (columns: text,label)
DATA_DIR = os.environ.get("DATA_DIR", str(REPO_ROOT / "data" / "data_splits"))
# Results go to <OUT_DIR>/<model>_<exp>[_pilot][_<tag>]/
OUT_DIR = os.environ.get("OUT_DIR", str(REPO_ROOT / "results"))
# ==========================================================================================
# Class index = position in this list, so CSV labels are 0=negative, 1=neutral, 2=positive.
LABEL_WORDS = ["negative", "neutral", "positive"]
ID2LABEL = dict(enumerate(LABEL_WORDS))

PROMPT = ("Classify the sentiment of the following code-mixed text as negative, "
          "neutral or positive.\n\nText: {text}\n\n"
          "Answer with exactly one word: negative, neutral or positive.")
# Fixed date passed to the chat template, so that prompts do not change from day to day.
CHAT_DATE = " Nov 2026"

# Training, validation and evaluation splits (CSV file names without ".csv").
EXPS = {
    "zeroshot": dict(train=None, val=None, evals=["hinglish_test", "taglish_test"]),
    "cross":    dict(train="hinglish_train", val="hinglish_validation", evals=["taglish_test", "hinglish_test"]),
    "indomain": dict(train="taglish_train", val="taglish_validation", evals=["taglish_test", "hinglish_test"]),
    "en_cross": dict(train="english_train", val="english_validation", evals=["taglish_test", "hinglish_test"]),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sealion", choices=list(MODEL_SOURCES))
    p.add_argument("--model_path", default=None,
                   help="override MODEL_SOURCES[model]: a local folder or a Hugging Face repo id")
    p.add_argument("--exp", default=None, choices=list(EXPS) + ["all"])
    p.add_argument("--pilot", action="store_true", help="tiny run on the *_pilot sets to test the code")
    p.add_argument("--data_dir", default=DATA_DIR)
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--tag", default="", help="suffix for the results folder, e.g. lr1e-4 for tuning runs")
    p.add_argument("--skip_done", action="store_true", help="skip if summary.json already exists")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train_bs", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_bs", type=int, default=16)
    p.add_argument("--max_text_tokens", type=int, default=200)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--no_4bit", action="store_true", help="load in bf16/fp16 instead of 4-bit")
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.load_4bit = not a.no_4bit
    a.model_key = a.model
    return a


def resolve_model_path(a):
    """Local folder (absolute path) or HF repo id served from the offline cache."""
    src = a.model_path or MODEL_SOURCES[a.model]
    if not src:
        raise ValueError(f"No model location for {a.model}: set LLAMA_DIR or pass --model_path.")
    if src.startswith(("/", ".", "~")):                      # local folder
        path = Path(src).expanduser()
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"No model at {path} (config.json missing). "
                                    f"Check LLAMA_DIR or --model_path.")
        return str(path)
    from huggingface_hub import try_to_load_from_cache       # repo id -> must be in the cache
    if not isinstance(try_to_load_from_cache(src, "config.json"), str):
        raise FileNotFoundError(
            f"{src} is not in the Hugging Face cache ({os.environ['HF_HOME']}). "
            f"Pre-fetch it once on the login node with the same HF_HOME.")
    return src


# %% [2] Data + prompts ---------------------------------------------------------
def load_split(data_dir, name):
    df = pd.read_csv(Path(data_dir) / f"{name}.csv")
    assert {"text", "label"} <= set(df.columns), f"{name}: need columns text,label"
    return df[["text", "label"]].dropna().reset_index(drop=True)


def make_prompts(tok, texts, max_text_tokens):
    """Wrap every text in the instruction prompt using the model's chat template."""
    prompts = []
    for t in texts:
        ids = tok(str(t), add_special_tokens=False)["input_ids"][:max_text_tokens]
        t = tok.decode(ids)                                   # truncate the TEXT, not the instruction
        msgs = [{"role": "user", "content": PROMPT.format(text=t)}]
        prompts.append(tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, date_string=CHAT_DATE))
    return prompts


def get_label_token_ids(tok):
    """First token of each label word (lower- and Capitalised variant)."""
    groups = []
    for w in LABEL_WORDS:
        variants = {w, w.capitalize()}
        groups.append(sorted({tok(v, add_special_tokens=False)["input_ids"][0] for v in variants}))
    flat = [i for g in groups for i in g]
    assert len(flat) == len(set(flat)), f"Label words share a first token: {groups}"
    return groups


def class_scores(last_logits_, label_groups):
    """(batch, vocab) logits -> (batch, 3) scores, one per class."""
    return torch.stack([torch.logsumexp(last_logits_[:, g].float(), dim=-1)
                        for g in label_groups], dim=-1)


# %% [3] Model loading ----------------------------------------------------------
def load_model_and_tokenizer(a):
    model_path = resolve_model_path(a)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "left"                 # so the LAST position is the answer position
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_cuda = torch.cuda.is_available()
    if use_cuda and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif use_cuda:
        dtype = torch.float16
    else:
        dtype = torch.float32                 # CPU (only sensible for tiny test models)
    # transformers renamed torch_dtype -> dtype in 4.56
    dtype_kw = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
    kwargs = {dtype_kw: dtype, "local_files_only": True}
    if use_cuda:
        kwargs["device_map"] = {"": 0}        # whole model on GPU 0
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    print(f"Loaded {model_path}  dtype={dtype}  cuda={use_cuda}  4bit={a.load_4bit}", flush=True)
    return model, tok


def input_device(model):
    return model.get_input_embeddings().weight.device


def last_logits(model, batch):
    """Logits at the final position only (saves memory)."""
    try:
        out = model(**batch, logits_to_keep=1)
    except TypeError:                         # older transformers
        out = model(**batch)
    return out.logits[:, -1, :]


# %% [4] Prediction + metrics ---------------------------------------------------
@torch.no_grad()
def predict(model, tok, texts, label_groups, a):
    model.eval()
    prompts = make_prompts(tok, texts, a.max_text_tokens)
    scores = []
    for i in range(0, len(prompts), a.eval_bs):
        batch = tok(prompts[i:i + a.eval_bs], return_tensors="pt", padding=True,
                    add_special_tokens=False).to(input_device(model))
        scores.append(class_scores(last_logits(model, batch), label_groups).cpu())
    scores = torch.cat(scores).numpy()
    return scores.argmax(axis=1), scores


def compute_metrics(y, p):
    f1s = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)),
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)),
            "f1_per_class": {ID2LABEL[i]: float(f) for i, f in enumerate(f1s)},
            "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
            "pred_distribution": {ID2LABEL[i]: int((p == i).sum()) for i in range(3)}}


def evaluate_and_save(model, tok, name, df, label_groups, a, out):
    t0 = time.time()
    pred, scores = predict(model, tok, df["text"].tolist(), label_groups, a)
    m = compute_metrics(df["label"].values, pred)
    print(f"[{name}] n={m['n']}  acc={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f}  "
          f"pred={m['pred_distribution']}  ({time.time() - t0:.0f}s)", flush=True)
    (out / f"metrics_{name}.json").write_text(json.dumps(m, indent=2))
    res = df.copy()
    res["pred"] = pred
    for i in range(3):
        res[f"score_{ID2LABEL[i]}"] = scores[:, i]
    res.to_csv(out / f"preds_{name}.csv", index=False)
    return m


# %% [5] LoRA training ----------------------------------------------------------
def train_lora(model, tok, train_df, val_df, label_groups, a):
    from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict, prepare_model_for_kbit_training)
    if a.load_4bit:
        model = prepare_model_for_kbit_training(model)
    elif not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()    # needed for checkpointing + LoRA
    model.config.use_cache = False

    cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    prompts = make_prompts(tok, train_df["text"].tolist(), a.max_text_tokens)
    labels = train_df["label"].values
    n_steps = math.ceil(len(prompts) / (a.train_bs * a.grad_accum)) * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * n_steps), n_steps)
    rng = np.random.default_rng(a.seed)

    best_f1, best_state = -1.0, None
    for epoch in range(a.epochs):
        model.train()
        order = rng.permutation(len(prompts))
        running, t0 = [], time.time()
        for b, start in enumerate(range(0, len(order), a.train_bs)):
            idx = order[start:start + a.train_bs]
            batch = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(input_device(model))
            y = torch.tensor(labels[idx]).to(input_device(model))
            # loss = cross-entropy over the 3 class scores at the answer position
            loss = F.cross_entropy(class_scores(last_logits(model, batch), label_groups), y)
            (loss / a.grad_accum).backward()
            running.append(loss.item())
            if (b + 1) % a.grad_accum == 0 or start + a.train_bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if (b + 1) % 50 == 0:
                print(f"  epoch {epoch + 1} batch {b + 1}  loss {np.mean(running[-50:]):.4f}", flush=True)
        # validation after each epoch -> keep the best LoRA weights
        pred, _ = predict(model, tok, val_df["text"].tolist(), label_groups, a)
        vm = compute_metrics(val_df["label"].values, pred)
        print(f"epoch {epoch + 1}: train loss {np.mean(running):.4f}  "
              f"val acc {vm['accuracy']:.3f}  val macro-F1 {vm['macro_f1']:.3f}  ({time.time() - t0:.0f}s)",
              flush=True)
        if vm["macro_f1"] > best_f1:
            best_f1 = vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    set_peft_model_state_dict(model, best_state)        # go back to the best epoch
    print(f"Restored best LoRA weights (val macro-F1 {best_f1:.3f})", flush=True)
    return model, best_f1


# %% [6] Main -------------------------------------------------------------------
def run_experiment(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    exp = EXPS[a.exp]
    name = f"{a.model_key}_{a.exp}" + ("_pilot" if a.pilot else "") + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out_dir) / name
    if a.skip_done and (out / "summary.json").exists():
        print(f"=== {name} already done, skipping ===", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== {name} ===  results -> {out}", flush=True)

    # evaluation sets (pilot mode: the 50-item pilot sets)
    eval_names = exp["evals"]
    if a.pilot:
        eval_names = [n.split("_")[0] + "_pilot" for n in eval_names]
        eval_names = list(dict.fromkeys(eval_names))
    evals = {n: load_split(a.data_dir, n) for n in eval_names}

    model, tok = load_model_and_tokenizer(a)
    label_groups = get_label_token_ids(tok)
    print("label token ids:", dict(zip(LABEL_WORDS, label_groups)))
    summary = {"experiment": name, "model": resolve_model_path(a), "args": vars(a)}

    if exp["train"]:                                       # LoRA experiments
        train_df = load_split(a.data_dir, exp["train"])
        val_df = load_split(a.data_dir, exp["val"])
        if a.pilot:                                        # tiny run, only to test the code
            train_df = train_df.sample(n=min(64, len(train_df)), random_state=a.seed).reset_index(drop=True)
            val_df = val_df.sample(n=min(48, len(val_df)), random_state=a.seed).reset_index(drop=True)
            a.epochs = 1
        print(f"train rows {len(train_df)}  val rows {len(val_df)}", flush=True)
        model, best_val = train_lora(model, tok, train_df, val_df, label_groups, a)
        summary["best_val_macro_f1"] = best_val
        model.save_pretrained(out / "adapter")             # small LoRA weights only

    summary["results"] = {n: evaluate_and_save(model, tok, n, df, label_groups, a, out)
                          for n, df in evals.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("Done. Summary:", out / "summary.json", flush=True)

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    a = get_args()
    if not a.exp:
        sys.exit("--exp is required (zeroshot, cross, indomain, en_cross or all)")
    exps = list(EXPS) if a.exp == "all" else [a.exp]
    for e in exps:
        ea = copy.copy(a)          # fresh copy so the pilot's epochs=1 does not leak
        ea.exp = e
        print(f"\n>>> Starting experiment: {e}", flush=True)
        run_experiment(ea)


if __name__ == "__main__":
    main()
