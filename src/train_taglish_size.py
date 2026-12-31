#!/usr/bin/env python
"""Taglish TRAINING-SIZE experiments (RQ2 learning curve), built on sc_llm_eval_sq.py (same prompt,
scores, loss, 4-bit loading, optimizer and best-epoch rule). Fully offline.

For one (pivot, size, seed):
  --pivot en / hing : load the stage-1 adapter (--init_adapter) and continue training it on a Taglish SUBSET   (= Seq En/Hing -> Tag)
  --pivot none      : fresh LoRA (same architecture as --lora_config_from) trained on the Taglish SUBSET only   (= Taglish-only)
  --size N          : number of Taglish training examples. Class-balanced, NESTED (100 inside 200 inside ...), and identical across the
                      three pivots for the same seed, so the pivot comparison is paired. The validation set (epoch selection) and the
                      test set never change. Size 0 / full 1800 runs already exist from your earlier experiments.
  --seed S          : TRAINING seed (LoRA init for `none`, data order, and - unless --subset_seed is given - which examples form the subset).

Data are loaded exactly like in sc_llm_eval_sq.py: read_csv(...)[['text','label']].dropna(). Rows with an empty / NA-like text are therefore
dropped, as in all earlier runs, which keeps the test set identical to the earlier predictions. The script PRINTS how many rows were
dropped and what they looked like, so you can see where missing rows come from.

Paths default to folders inside the repository. Override them with environment
variables (LLAMA_DIR, SEALION_ID, DATA_DIR, OUT_DIR, HF_HOME) or with the
command-line options --model_path, --data_dir and --out_dir.

Examples (from the repository root)
-----------------------------------
python -u src/train_taglish_size.py --pivot hing --size 200 --seed 42 \\
    --init_adapter results/sealion_cross/adapter \\
    --lr 1e-4 --epochs 6 --skip_done --also_hinglish

python -u src/train_taglish_size.py --pivot none --size 200 --seed 42 \\
    --lora_config_from results/sealion_cross/adapter \\
    --lr 1e-4 --epochs 6 --skip_done --also_hinglish
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

# ---- everything offline; must be set BEFORE importing transformers ----
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Repository root (this file is in <root>/src/).
REPO_ROOT = Path(__file__).resolve().parents[1]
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

# ============ PATHS: set by environment variable or command line, not by editing ============
MODEL_SOURCES = {
    "llama31": os.environ.get("LLAMA_DIR"),      # local folder (Llama-3.1-8B-Instruct); no default
    "sealion": os.environ.get("SEALION_ID", "aisingapore/Llama-SEA-LION-v3-8B-IT"),   # repo id in HF_HOME
}
DATA_DIR = os.environ.get("DATA_DIR", str(REPO_ROOT / "data" / "data_splits"))
# Results go to <OUT_DIR>/<model>_size_<pivot>_n<size>_s<seed>[_pilot][_<tag>]/ inside tag_size/
OUT_DIR = str(Path(os.environ.get("OUT_DIR", str(REPO_ROOT / "results"))) / "tag_size")
# ==========================================================================================

# Class index = position in this list, so CSV labels are 0=negative, 1=neutral, 2=positive.
LABEL_WORDS = ["negative", "neutral", "positive"]
ID2LABEL = dict(enumerate(LABEL_WORDS))

PROMPT = ("Classify the sentiment of the following code-mixed text as negative, "
          "neutral or positive.\n\nText: {text}\n\n"
          "Answer with exactly one word: negative, neutral or positive.")
# Fixed date passed to the chat template, so that prompts do not change from day to day.
CHAT_DATE = " Nov 2026"

TRAIN_SET, VAL_SET, TEST_SET, PILOT_SET = "taglish_train", "taglish_validation", "taglish_test", "taglish_pilot"
HING_TEST_SET = "hinglish_test"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sealion", choices=list(MODEL_SOURCES))
    p.add_argument("--model_path", default=None, help="override MODEL_SOURCES[model]: local folder or HF repo id")
    p.add_argument("--pivot", required=True, choices=["none", "en", "hing"])
    p.add_argument("--size", type=int, required=True, help="number of Taglish TRAINING examples")
    p.add_argument("--init_adapter", default=None,
                   help="stage-1 adapter folder (required for en / hing), e.g. .../sealion_cross/adapter or .../sealion_en_cross/adapter")
    p.add_argument("--lora_config_from", default=None,
                   help="for --pivot none: adapter folder whose LoRA config (rank, alpha, targets, dropout) is copied")
    p.add_argument("--pilot", action="store_true", help="tiny run on the taglish pilot set to test the code")
    p.add_argument("--also_hinglish", action="store_true", help="also predict hinglish_test (reverse-direction check)")
    p.add_argument("--data_dir", default=DATA_DIR)
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--tag", default="")
    p.add_argument("--skip_done", action="store_true", help="skip if summary.json already exists")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train_bs", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_bs", type=int, default=16)
    p.add_argument("--max_text_tokens", type=int, default=200)
    p.add_argument("--no_4bit", action="store_true", help="load in bf16/fp16 instead of 4-bit")
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=42, help="TRAINING seed")
    p.add_argument("--subset_seed", type=int, default=None, help="default: same as --seed")
    a = p.parse_args()
    a.load_4bit = not a.no_4bit
    a.model_key = a.model
    if a.pivot != "none" and not a.init_adapter:
        p.error("--pivot en/hing needs --init_adapter")
    return a


def resolve_model_path(a):
    src = a.model_path or MODEL_SOURCES[a.model]
    if not src:
        raise ValueError(f"No model location for {a.model}: set LLAMA_DIR or pass --model_path.")
    if src.startswith(("/", ".", "~")):
        path = Path(src).expanduser()
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"No model at {path} (config.json missing). Check LLAMA_DIR or --model_path.")
        return str(path)
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(src, "config.json"), str):
        raise FileNotFoundError(f"{src} is not in the Hugging Face cache ({os.environ['HF_HOME']}). "
                                f"Pre-fetch it once on the login node with the same HF_HOME.")
    return src


# %% Data + prompts (identical to sc_llm_eval_sq.py, plus diagnostics and the subset) -----------------
def load_split(data_dir, name):
    path = Path(data_dir) / f"{name}.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)            # untouched text, for diagnostics only
    df = pd.read_csv(path)
    assert {"text", "label"} <= set(df.columns), f"{name}: need columns text,label"
    df = df[["text", "label"]]
    df["orig_row"] = np.arange(len(df))
    kept = df.dropna().copy()                                            # <- same rule as sc_llm_eval_sq.py
    n_drop = len(df) - len(kept)
    if n_drop:
        gone = df.index.difference(kept.index)
        ex = [(int(i), raw.loc[i, "text"][:40], raw.loc[i, "label"]) for i in gone[:6]]
        print(f"NOTE {name}: dropna removed {n_drop} of {len(df)} rows (row, raw text, raw label): {ex}", flush=True)
    kept["label"] = kept["label"].astype(int)
    return kept.reset_index(drop=True)


def make_subset(df, size, seed):
    """Class-balanced and nested: class c gets size//3 (+1 for the first size%3 classes) rows = prefix of a fixed shuffle."""
    parts = []
    for c in range(3):
        pool = df[df["label"] == c]
        need = size // 3 + (1 if c < size % 3 else 0)
        if need > len(pool):
            raise ValueError(f"class {c} has only {len(pool)} usable training rows but size {size} needs {need}")
        perm = np.random.default_rng([seed, c]).permutation(len(pool))
        parts.append(pool.iloc[perm[:need]])
    return pd.concat(parts).reset_index(drop=True)


def make_prompts(tok, texts, max_text_tokens):
    prompts = []
    for t in texts:
        ids = tok(str(t), add_special_tokens=False)["input_ids"][:max_text_tokens]
        t = tok.decode(ids)                                   # truncate the TEXT, not the instruction
        msgs = [{"role": "user", "content": PROMPT.format(text=t)}]
        prompts.append(tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, date_string=CHAT_DATE))
    return prompts


def get_label_token_ids(tok):
    groups = []
    for w in LABEL_WORDS:
        variants = {w, w.capitalize()}
        groups.append(sorted({tok(v, add_special_tokens=False)["input_ids"][0] for v in variants}))
    flat = [i for g in groups for i in g]
    assert len(flat) == len(set(flat)), f"Label words share a first token: {groups}"
    return groups


def class_scores(last_logits_, label_groups):
    return torch.stack([torch.logsumexp(last_logits_[:, g].float(), dim=-1) for g in label_groups], dim=-1)


# %% Model loading (identical to sc_llm_eval_sq.py) ---------------------------------------------------
def load_model_and_tokenizer(a):
    model_path = resolve_model_path(a)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_cuda = torch.cuda.is_available()
    if use_cuda and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif use_cuda:
        dtype = torch.float16
    else:
        dtype = torch.float32
    dtype_kw = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
    kwargs = {dtype_kw: dtype, "local_files_only": True}
    if use_cuda:
        kwargs["device_map"] = {"": 0}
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
    try:
        out = model(**batch, logits_to_keep=1)
    except TypeError:
        out = model(**batch)
    return out.logits[:, -1, :]


# %% Prediction + metrics (identical to sc_llm_eval_sq.py; id column added) ---------------------------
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
    res = pd.DataFrame({"id": df["orig_row"].values, "text": df["text"].values, "label": df["label"].values, "pred": pred})
    for i in range(3):
        res[f"score_{ID2LABEL[i]}"] = scores[:, i]
    res.to_csv(out / f"preds_{name}.csv", index=False)
    return m


# %% Training: stage-1 adapter (or a fresh LoRA) continued on the Taglish subset ---------------
def train_taglish(model, tok, train_df, val_df, label_groups, a):
    from peft import (LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict, prepare_model_for_kbit_training)
    if a.load_4bit:
        model = prepare_model_for_kbit_training(model)
    elif not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False

    if a.pivot == "none":
        if a.lora_config_from:
            cfg = LoraConfig.from_pretrained(a.lora_config_from)
            cfg.inference_mode = False
            print(f"Fresh LoRA with the config of {a.lora_config_from}: r={cfg.r} alpha={cfg.lora_alpha} "
                  f"targets={cfg.target_modules}", flush=True)
        else:
            # Fallback only. These target modules differ from stage 1 in sc_llm_eval.py, which also
            # adapts gate_proj, up_proj and down_proj. Use --lora_config_from for comparable runs.
            cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
            print("WARNING: no --lora_config_from given; using r=16 alpha=32 q,k,v,o. Match your earlier runs!", flush=True)
        model = get_peft_model(model, cfg)
    else:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        print(f"Continuing from stage-1 adapter: {a.init_adapter}", flush=True)
    model.print_trainable_parameters()

    prompts = make_prompts(tok, train_df["text"].tolist(), a.max_text_tokens)
    labels = train_df["label"].values
    n_steps = math.ceil(len(prompts) / (a.train_bs * a.grad_accum)) * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * n_steps), n_steps)
    rng = np.random.default_rng(a.seed)

    best_f1, best_state, best_epoch = -1.0, None, 0
    for epoch in range(a.epochs):
        model.train()
        order = rng.permutation(len(prompts))
        running, t0 = [], time.time()
        for b, start in enumerate(range(0, len(order), a.train_bs)):
            idx = order[start:start + a.train_bs]
            batch = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(input_device(model))
            y = torch.tensor(labels[idx]).to(input_device(model))
            loss = F.cross_entropy(class_scores(last_logits(model, batch), label_groups), y)
            (loss / a.grad_accum).backward()
            running.append(loss.item())
            if (b + 1) % a.grad_accum == 0 or start + a.train_bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if (b + 1) % 50 == 0:
                print(f"  epoch {epoch + 1} batch {b + 1}  loss {np.mean(running[-50:]):.4f}", flush=True)
        pred, _ = predict(model, tok, val_df["text"].tolist(), label_groups, a)
        vm = compute_metrics(val_df["label"].values, pred)
        print(f"epoch {epoch + 1}: train loss {np.mean(running):.4f}  "
              f"val acc {vm['accuracy']:.3f}  val macro-F1 {vm['macro_f1']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if vm["macro_f1"] > best_f1:
            best_f1, best_epoch = vm["macro_f1"], epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    set_peft_model_state_dict(model, best_state)
    print(f"Restored best LoRA weights (epoch {best_epoch}, val macro-F1 {best_f1:.3f})", flush=True)
    return model, best_f1, best_epoch


# %% Main --------------------------------------------------------------------------------------
def main():
    a = get_args()
    if a.pivot != "none" and not (Path(a.init_adapter) / "adapter_config.json").exists():
        raise FileNotFoundError(f"Stage-1 adapter not found (adapter_config.json missing): {a.init_adapter}")

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    name = f"{a.model_key}_size_{a.pivot}_n{a.size}_s{a.seed}" + ("_pilot" if a.pilot else "") + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out_dir) / name
    if a.skip_done and (out / "summary.json").exists():
        print(f"=== {name} already done, skipping ===", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== {name} ===  results -> {out}", flush=True)

    test_name = PILOT_SET if a.pilot else TEST_SET
    evals = {test_name: load_split(a.data_dir, test_name)}
    if a.also_hinglish and not a.pilot:
        evals[HING_TEST_SET] = load_split(a.data_dir, HING_TEST_SET)

    full_train = load_split(a.data_dir, TRAIN_SET)
    val_df = load_split(a.data_dir, VAL_SET)
    print(f"usable taglish train rows {len(full_train)}  class counts "
          f"{full_train['label'].value_counts().sort_index().to_dict()}", flush=True)
    for c in range(3):                                           # eyeball the label coding
        print(f"  label {c} = '{ID2LABEL[c]}' e.g. {full_train[full_train['label'] == c]['text'].head(2).str[:80].tolist()}")
    train_df = make_subset(full_train, a.size, a.subset_seed if a.subset_seed is not None else a.seed)
    if a.pilot:
        train_df = train_df.head(min(48, len(train_df)))
        val_df = val_df.sample(n=min(48, len(val_df)), random_state=a.seed).reset_index(drop=True)
        a.epochs = 1
    train_df.to_csv(out / "train_subset.csv", index=False)
    print(f"subset: {len(train_df)} rows {train_df['label'].value_counts().sort_index().to_dict()}  "
          f"val rows {len(val_df)}", flush=True)

    model, tok = load_model_and_tokenizer(a)
    label_groups = get_label_token_ids(tok)
    print("label token ids:", dict(zip(LABEL_WORDS, label_groups)))
    summary = {"experiment": name, "model": resolve_model_path(a), "args": vars(a),
               "n_train_subset": len(train_df), "n_train_usable": len(full_train)}

    model, best_val, best_epoch = train_taglish(model, tok, train_df, val_df, label_groups, a)
    summary["best_val_macro_f1"], summary["best_epoch"] = best_val, best_epoch
    model.save_pretrained(out / "adapter")

    summary["results"] = {n: evaluate_and_save(model, tok, n, df, label_groups, a, out) for n, df in evals.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("Done. Summary:", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
