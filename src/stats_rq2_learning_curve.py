#!/usr/bin/env python3
"""
RQ2: effect of a pivot variety (English / Hinglish) on Taglish results, Sealion only.

Pivot conditions:  none = no pivot (zero-shot, or Taglish-only if size > 0)
                   en   = English pivot LoRA, then (optionally) Taglish LoRA of `size` examples
                   hing = Hinglish pivot LoRA, then (optionally) Taglish LoRA of `size` examples
Size = number of Taglish TRAINING examples used in the Taglish fine-tuning stage (0 = none: pivot-only / zero-shot).
       The TEST set is always the same for every cell.
Seed = training seed (LoRA init, data order, sampling of subsets). Inference is deterministic, so seeds apply to training only.
       (The --seed option below is only the random seed of the bootstrap resampling.)

WHERE THE PREDICTION FILES COME FROM (any mix of the three sources):
  1) --cross_dir RnD/results/cross
        {cross_dir}/{model}_cross/preds_{testset}_test.csv      -> pivot=hing, size=0   (Hinglish-cross)
        {cross_dir}/{model}_en_cross/preds_{testset}_test.csv   -> pivot=en,   size=0   (English-cross)
  2) --zeroshot_file "zero-shot/{model}_preds_{testset}_test.csv"   -> pivot=none, size=0 (zero-shot)
  3) --manifest cells.csv   for everything else (Taglish-only, sequential, learning-curve runs), columns:
        pivot,size,seed,path      e.g.  none,1800,1,RnD/results/taglish_only/preds_taglish_test.csv
        ({model} and {testset} may be used inside path)
Each prediction file: delimiter auto-detected, columns id, text, gold(or label), pred; score_* ignored.
A size is analysed only if all three pivots exist for it (otherwise it is skipped with a note).

TESTS (all on the same test items, so paired):
  * per size: paired bootstrap (acc, macro-F1) + exact McNemar on accuracy (majority vote over seeds)
        P1 hing - none   P2 en - none   P3 hing - en        (at size 0 these are the B1-B3 questions)
  * trend over sizes (needs >= 2 sizes above 0): slope of the diff on log(size)
  * low-resource benefit (sizes <= --low_max), equivalence TOST at the largest size (needs sizes above 0)
With one seed the intervals reflect test-set sampling only, NOT training-seed variance.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

PIVOTS = ["none", "en", "hing"]
CONTRASTS = [("P1", "hing", "none"), ("P2", "en", "none"), ("P3", "hing", "en")]
DELIMS = [",", "\t", ";", "|"]
ALIASES = {
    "id": ["id", "d", "idx", "index", "item_id", "example_id", "uid", "unnamed: 0", ""],
    "gold": ["gold", "label", "labels", "true_label", "truth", "y_true", "target", "gold_label"],
    "pred": ["pred", "prediction", "predicted", "y_pred", "pred_label", "predicted_label"],
    "text": ["text", "sentence", "tweet", "input"],
}


# ----------------------------------------------------------------------------
# Reading and cleaning (same logic as stats_familyA.py)
# ----------------------------------------------------------------------------
def resolve(path):
    if os.path.isfile(path):
        return path
    cands = sorted(f for f in glob.glob(glob.escape(path) + "*") if os.path.isfile(f))
    if len(cands) == 1:
        return cands[0]
    return None


def read_table(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        head = f.readline()
    counts = {d: head.count(d) for d in DELIMS}
    delim = max(counts, key=counts.get)
    if counts[delim] == 0:
        raise ValueError(f"{path}: header '{head.strip()[:80]}' has no delimiter (comma/tab/;/|)")
    last_err = None
    for quoting in (csv.QUOTE_MINIMAL, csv.QUOTE_NONE):
        try:
            df = pd.read_csv(path, sep=delim, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                             encoding_errors="replace", quoting=quoting, engine="python")
            break
        except Exception as e:                                  # noqa: BLE001
            last_err = e
    else:
        raise ValueError(f"{path}: cannot parse ({last_err})")
    df.columns = [re.sub(r"\s+", " ", str(c).replace("﻿", "")).strip().strip("\"'").strip().lower()
                  for c in df.columns]
    return df, delim


def pick_columns(df, path):
    out = {}
    for canon, names in ALIASES.items():
        hit = next((n for n in names if n in df.columns), None)
        if hit:
            out[canon] = hit
    for need in ("gold", "pred"):
        if need not in out:
            raise ValueError(f"{path}: no '{need}' column. Columns found: {list(df.columns)}")
    return out


def clean_id(x):
    s = str(x).strip().strip("\"'")
    return s.split(".")[0] if re.fullmatch(r"-?\d+\.0+", s) else s


def make_label_cleaner(labels, int_map):
    syn = {}
    for l in labels:
        syn[l] = l
        if len(l) >= 3:
            syn[l[:3]] = l
    if set(labels) == {"negative", "neutral", "positive"}:
        syn.update({"negativ": "negative", "positiv": "positive", "neg": "negative", "pos": "positive",
                    "neu": "neutral", "neut": "neutral"})
    for i, name in enumerate(int_map or []):
        syn[str(i)] = name

    def clean(x):
        s = str(x).replace("﻿", "").strip().strip("\"'`.,;:!?()[]{}<>*").strip().lower()
        s = re.sub(r"\s+", " ", s)
        if re.fullmatch(r"-?\d+\.0+", s):
            s = s.split(".")[0]
        if s in ("", "nan", "none", "null", "na", "n/a"):
            return None
        return syn.get(s)
    return clean


def load_file(path, args, clean, report, tag):
    df, delim = read_table(path)
    cols = pick_columns(df, path)
    n_raw = len(df)
    out = pd.DataFrame(index=df.index)
    if "id" in cols:
        out["id"] = df[cols["id"]].map(clean_id)
    else:
        print(f"WARNING: {os.path.basename(path)}: no id column (columns: {list(df.columns)}); using row order",
              file=sys.stderr)
        out["id"] = [f"row{i}" for i in range(n_raw)]
    out["text"] = df[cols["text"]].astype(str).str.strip() if "text" in cols else None
    out["gold"] = df[cols["gold"]].map(clean)
    out["pred"] = df[cols["pred"]].map(clean)
    bad_gold, bad_pred = out["gold"].isna(), out["pred"].isna()
    if bad_gold.all():
        raise ValueError(f"{path}: NO gold value matches labels {args.labels}. Found: "
                         f"{df[cols['gold']].value_counts().head(8).to_dict()}. If numeric, use --int_map "
                         f"negative neutral positive (0,1,2 in that order).")
    if bad_pred.all():
        raise ValueError(f"{path}: NO pred value matches labels {args.labels}. Found: "
                         f"{df[cols['pred']].value_counts().head(8).to_dict()}.")
    out = out[~bad_gold].copy()
    out["has_id"] = "id" in cols
    if "text" in cols:                                     # text key for pairing: normalised text + occurrence number
        norm = out["text"].map(lambda s: re.sub(r"\s+", " ", str(s)).strip().lower())
        out["tkey"] = norm + "#" + norm.groupby(norm).cumcount().astype(str)
    else:
        out["tkey"] = None
    if out["id"].duplicated().any():
        raise ValueError(f"{path}: duplicated ids, e.g. {out.loc[out['id'].duplicated(keep=False), 'id'].unique()[:5].tolist()}")
    report.append(dict(cell=tag, file=path, delimiter=repr(delim), rows_in_file=n_raw,
                       dropped_bad_gold=int(bad_gold.sum()), invalid_pred=int(bad_pred[~bad_gold].sum())))
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Which file belongs to which cell
# ----------------------------------------------------------------------------
def collect_cells(args):
    cells, ts = {}, args.testset

    def add(pv, size, seed, path):
        key = (pv, int(size), int(seed))
        real = resolve(path)
        if real is None:
            print(f"WARNING: file not found for {key}: {path}", file=sys.stderr)
            return
        if key in cells and cells[key] != real:
            print(f"WARNING: {key} defined twice, using {real}", file=sys.stderr)
        cells[key] = real

    fill = lambda p: p.replace("{model}", args.model).replace("{testset}", ts)       # noqa: E731
    if args.cross_dir:
        add("hing", 0, args.cross_seed, os.path.join(args.cross_dir, f"{args.model}_cross", f"preds_{ts}_test.csv"))
        add("en", 0, args.cross_seed, os.path.join(args.cross_dir, f"{args.model}_en_cross", f"preds_{ts}_test.csv"))
    if args.zeroshot_file:
        add("none", 0, args.cross_seed, fill(args.zeroshot_file))
    if args.manifest:
        mf = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
        mf.columns = [c.strip().lower() for c in mf.columns]
        if {"pivot", "size", "seed", "path"} - set(mf.columns):
            sys.exit(f"ERROR: manifest needs columns pivot,size,seed,path; found {list(mf.columns)}")
        for r in mf.itertuples():
            pv = r.pivot.strip().lower()
            if pv not in PIVOTS:
                sys.exit(f"ERROR: manifest pivot '{r.pivot}' not in {PIVOTS}")
            add(pv, int(r.size), int(r.seed), fill(r.path.strip()))
    if not cells:
        sys.exit("ERROR: no prediction files found. Check --cross_dir / --zeroshot_file / --manifest.")
    return cells


def select_cells(args, cells):
    sizes, seeds_of = [], {}
    for size in sorted({k[1] for k in cells}):
        if args.sizes and size not in args.sizes:
            continue
        if args.seeds == ["auto"]:
            per = [{k[2] for k in cells if k[0] == pv and k[1] == size} for pv in PIVOTS]
            seeds = sorted(set.intersection(*per))
        else:
            seeds = [int(s) for s in args.seeds]
        missing = [(pv, s) for pv in PIVOTS for s in seeds if (pv, size, s) not in cells]
        if not seeds or missing:
            print(f"NOTE: size {size} skipped, missing cells (pivot, seed): {missing or 'no common seed'}",
                  file=sys.stderr)
            continue
        sizes.append(size)
        seeds_of[size] = seeds
    if not sizes:
        sys.exit("ERROR: no size has all three pivots (none, en, hing). Add the missing files (e.g. via --manifest).")
    return sizes, seeds_of


def load_all(args, cells, sizes, seeds_of, report):
    need = {(pv, sz, s): cells[(pv, sz, s)] for sz in sizes for pv in PIVOTS for s in seeds_of[sz]}
    clean = make_label_cleaner(args.labels, args.int_map)
    frames = {k: load_file(p, args, clean, report, "|".join(map(str, k))) for k, p in need.items()}

    mode = args.pair_on
    if mode == "auto":                                     # real ids only if EVERY file has an id column
        mode = "id" if all(bool(f["has_id"].iloc[0]) for f in frames.values()) else "text"
    if mode == "text":
        for k, f in frames.items():
            if f["tkey"].isna().any():
                raise ValueError(f"{k}: --pair_on text needs a text column in every prediction file")
            f["id"] = f["tkey"]
    print(f"Pairing items by {mode}", file=sys.stderr)

    ref_key = next(iter(frames))
    ref = frames[ref_key][["id", "text", "gold"]]
    keep = ref["id"]
    for f in frames.values():
        keep = keep[keep.isin(f["id"])]
    ref = ref[ref["id"].isin(keep)].reset_index(drop=True)
    if len(ref) == 0:
        raise ValueError("no ids shared by all prediction files. Example ids: " +
                         "; ".join(f"{k}: {f['id'].head(2).tolist()}" for k, f in list(frames.items())[:3]))
    lost = max(len(f) for f in frames.values()) - len(ref)
    if lost > 0:
        print(f"NOTE: using the {len(ref)} items present in ALL {len(frames)} files "
              f"({lost} items occur in some file but not in all)", file=sys.stderr)

    norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()                    # noqa: E731
    bad_ids, golds = set(), {}
    for k, f in frames.items():
        sub = f.set_index("id").loc[ref["id"]]
        golds[k] = sub["gold"].to_numpy()
        gm = sub["gold"].to_numpy() != ref["gold"].to_numpy()
        bad_ids |= set(ref["id"][gm])
        if sub["text"].notna().all() and ref["text"].notna().all():
            tm = np.array([norm(a) != norm(b) for a, b in zip(sub["text"], ref["text"])])
            if tm.mean() > 0.05:
                raise ValueError(f"{k}: {int(tm.sum())}/{len(ref)} rows have different text than {ref_key}: "
                                 f"the files are not the same items")
    if bad_ids:
        os.makedirs(args.out_dir, exist_ok=True)
        mm = pd.DataFrame({"id": ref["id"], "text": ref["text"]})
        for k, v in golds.items():
            mm["gold_" + "|".join(map(str, k))] = v
        mm = mm[mm["id"].isin(bad_ids)]
        path = os.path.join(args.out_dir, "gold_mismatch.csv")
        mm.to_csv(path, index=False)
        if args.on_gold_mismatch != "drop":
            raise ValueError(f"gold label differs between prediction files for {len(bad_ids)}/{len(ref)} ids "
                             f"(listed in {path}). Settle which label is right, or rerun with "
                             f"--on_gold_mismatch drop to use the {len(ref) - len(bad_ids)} agreeing items.")
        print(f"NOTE: dropped {len(bad_ids)} items with conflicting gold labels (list: {path})", file=sys.stderr)
        ref = ref[~ref["id"].isin(bad_ids)].reset_index(drop=True)

    enc = {l: i for i, l in enumerate(args.labels)}
    g = ref["gold"].map(enc).astype(int).to_numpy()
    data = {}
    for k, f in frames.items():
        sub = f.set_index("id").loc[ref["id"]]
        data[k] = sub["pred"].map(enc).fillna(-1).astype(int).to_numpy()
    used = pd.DataFrame([dict(pivot=k[0], size=k[1], seed=k[2], file=need[k], n_used=len(g),
                              invalid_pred=int((v == -1).sum())) for k, v in data.items()])
    return g, data, used


# ----------------------------------------------------------------------------
# Metrics and bootstrap
# ----------------------------------------------------------------------------
def _stats(W, g, p, K):
    cols = [(g == p)]
    for k in range(K):
        cols += [(g == k) & (p == k), (p == k) & (g != k), (g == k) & (p != k)]
    S = W @ np.stack(cols, axis=1).astype(float)
    n = W.sum(axis=1)
    f1s = []
    for k in range(K):
        tp, fp, fn = S[:, 1 + 3 * k], S[:, 2 + 3 * k], S[:, 3 + 3 * k]
        d = 2 * tp + fp + fn
        f1s.append(np.divide(2 * tp, d, out=np.zeros_like(d), where=d > 0))
    return S[:, 0] / n, np.mean(f1s, axis=0)


def cell_stats(W, g, data, pv, size, seeds, K):
    accs, f1s = zip(*[_stats(W, g, data[(pv, size, s)], K) for s in seeds])
    return np.mean(accs, axis=0), np.mean(f1s, axis=0), accs, f1s


def bootstrap_cells(g, data, sizes, seeds_of, K, n_boot, rng):
    n = len(g)
    boot = {(pv, sz): ([], []) for pv in PIVOTS for sz in sizes}
    done = 0
    while done < n_boot:
        m = min(2000, n_boot - done)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=m).astype(float)
        for pv in PIVOTS:
            for sz in sizes:
                a, f, _, _ = cell_stats(W, g, data, pv, sz, seeds_of[sz], K)
                boot[(pv, sz)][0].append(a)
                boot[(pv, sz)][1].append(f)
        done += m
    return {k: {"acc": np.concatenate(v[0]), "macro_f1": np.concatenate(v[1])} for k, v in boot.items()}


def observed(g, data, sizes, seeds_of, K):
    one = np.ones((1, len(g)))
    obs, per_seed = {}, {}
    for pv in PIVOTS:
        for sz in sizes:
            a, f, aa, ff = cell_stats(one, g, data, pv, sz, seeds_of[sz], K)
            obs[(pv, sz)] = {"acc": float(a[0]), "macro_f1": float(f[0])}
            per_seed[(pv, sz)] = {"acc": [float(x[0]) for x in aa], "macro_f1": [float(x[0]) for x in ff]}
    return obs, per_seed


def boot_p(d):
    B = len(d)
    return float(min(1.0, 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1))))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def majority_vote(data, pv, size, seeds, K):
    P = np.stack([data[(pv, size, s)] for s in seeds])
    P = np.where(P < 0, K, P)
    counts = np.stack([(P == k).sum(0) for k in range(K + 1)], axis=1).astype(float)
    counts[np.arange(P.shape[1]), P[0]] += 0.5
    return counts.argmax(1)


def mcnemar_exact(g, pa, pb):
    ca, cb = pa == g, pb == g
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


# ----------------------------------------------------------------------------
def plot_curves(args, obs, boot, per_seed, sizes, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"none": "#6b6b6b", "en": "#D55E00", "hing": "#0072B2"}
    names = {"none": "Taglish only / zero-shot", "en": "English pivot → Taglish", "hing": "Hinglish pivot → Taglish"}
    pos = [s for s in sizes if s > 0]
    x0 = min(pos) / 2.0
    xs = {s: (x0 if s == 0 else s) for s in sizes}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, metric, title in zip(axes, ["macro_f1", "acc"], ["Macro-F1", "Accuracy"]):
        for pv in PIVOTS:
            x = [xs[s] for s in sizes]
            y = [obs[(pv, s)][metric] for s in sizes]
            lo = [np.percentile(boot[(pv, s)][metric], 2.5) for s in sizes]
            hi = [np.percentile(boot[(pv, s)][metric], 97.5) for s in sizes]
            ax.plot(x, y, marker="o", ms=4, lw=1.8, color=colors[pv], label=names[pv])
            ax.fill_between(x, lo, hi, color=colors[pv], alpha=0.15, lw=0)
            for s in sizes:
                v = per_seed[(pv, s)][metric]
                if len(v) > 1:
                    ax.scatter([xs[s]] * len(v), v, s=9, color=colors[pv], alpha=0.5, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([xs[s] for s in sizes])
        ax.set_xticklabels(["0" if s == 0 else str(s) for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Taglish training examples (0 = no Taglish stage)")
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    note = "band = 95% bootstrap over test items"
    if any(len(v["acc"]) > 1 for v in per_seed.values()):
        note += "; dots = individual seeds"
    fig.suptitle(f"{args.model}: effect of pivot variety on {args.testset} results ({note})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sealion")
    ap.add_argument("--testset", default="taglish", help="taglish (RQ2) or hinglish (reverse direction)")
    ap.add_argument("--cross_dir", default=None, help="e.g. RnD/results/cross (holds sealion_cross, sealion_en_cross, ...)")
    ap.add_argument("--cross_seed", type=int, default=1, help="seed number given to the cross runs and the zero-shot run")
    ap.add_argument("--zeroshot_file", default=None,
                    help='e.g. "zero-shot/{model}_preds_{testset}_test.csv" (extension optional)')
    ap.add_argument("--manifest", default=None, help="CSV with columns pivot,size,seed,path for all other runs")
    ap.add_argument("--sizes", nargs="+", type=int, default=None, help="restrict to these sizes (default: all found)")
    ap.add_argument("--seeds", nargs="+", default=["1"], help="1  |  1 2 3  |  auto")
    ap.add_argument("--labels", nargs="+", default=["negative", "neutral", "positive"])
    ap.add_argument("--int_map", nargs="+", default=None,
                    help="if labels are numbers: names for 0 1 2, e.g. negative neutral positive")
    ap.add_argument("--on_gold_mismatch", choices=["error", "drop"], default="error")
    ap.add_argument("--pair_on", choices=["auto", "id", "text"], default="auto",
                    help="how to match items across files: id column, or the tweet text. auto = id if every file has one, else text")
    ap.add_argument("--low_max", type=int, default=500)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap resampling (not a training seed)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out_dir", default="results/rq2")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    report = []
    cells = collect_cells(args)
    sizes, seeds_of = select_cells(args, cells)
    g, data, used = load_all(args, cells, sizes, seeds_of, report)
    used.to_csv(os.path.join(args.out_dir, "cells_used.csv"), index=False)
    pd.DataFrame(report).to_csv(os.path.join(args.out_dir, "cleaning_report.csv"), index=False)
    K = len(args.labels)
    rng = np.random.default_rng(args.seed)
    obs, per_seed = observed(g, data, sizes, seeds_of, K)
    boot = bootstrap_cells(g, data, sizes, seeds_of, K, args.n_boot, rng)
    pos = [s for s in sizes if s > 0]
    low = [s for s in pos if s <= args.low_max]
    metrics = ["acc", "macro_f1"]

    rows = []
    for pv in PIVOTS:
        for sz in sizes:
            r = dict(pivot=pv, size=sz, n_seeds=len(seeds_of[sz]), n_items=len(g))
            for mt in metrics:
                v = per_seed[(pv, sz)][mt]
                r[mt] = obs[(pv, sz)][mt]
                r[f"{mt}_ci_lo"] = float(np.percentile(boot[(pv, sz)][mt], 2.5))
                r[f"{mt}_ci_hi"] = float(np.percentile(boot[(pv, sz)][mt], 97.5))
                r[f"{mt}_seed_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
            rows.append(r)
    cells_tab = pd.DataFrame(rows)
    cells_tab.to_csv(os.path.join(args.out_dir, "cells.csv"), index=False)

    rows = []
    for cid, a, b in CONTRASTS:
        for sz in sizes:
            seeds = seeds_of[sz]
            n_a, n_c, p_mc = mcnemar_exact(g, majority_vote(data, a, sz, seeds, K), majority_vote(data, b, sz, seeds, K))
            for mt in metrics:
                d = boot[(a, sz)][mt] - boot[(b, sz)][mt]
                o = obs[(a, sz)][mt] - obs[(b, sz)][mt]
                sign_ok = ""
                if len(seeds) > 1:
                    ps = np.array(per_seed[(a, sz)][mt]) - np.array(per_seed[(b, sz)][mt])
                    sign_ok = f"{int(np.sum(np.sign(ps) == np.sign(o)))}/{len(ps)}"
                rows.append(dict(contrast=cid, pivot_a=a, pivot_b=b, size=sz, metric=mt, n_seeds=len(seeds),
                                 diff=o, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                                 p_raw=(p_mc if mt == "acc" else boot_p(d)),
                                 test=("McNemar exact (majority vote)" if mt == "acc" else "paired bootstrap"),
                                 p_boot=boot_p(d), seeds_same_sign=sign_ok, a_only_right=n_a, b_only_right=n_c))
    per = pd.DataFrame(rows)
    per["family"] = np.where(per["contrast"] == "P3", "P3", "P1+P2")
    per["p_holm"] = np.nan
    for (fam, mt), idx in per.groupby(["family", "metric"]).groups.items():
        per.loc[idx, "p_holm"] = holm(per.loc[idx, "p_raw"].values)
    per["sig_holm"] = per["p_holm"] < args.alpha
    per.drop(columns="family").to_csv(os.path.join(args.out_dir, "per_size_contrasts.csv"), index=False)

    summ = pd.DataFrame()
    if len(pos) >= 2:
        xc = np.log(np.array(pos, float))
        xc = xc - xc.mean()
        rows = []
        for cid, a, b in CONTRASTS:
            for mt in metrics:
                D = np.stack([boot[(a, s)][mt] - boot[(b, s)][mt] for s in pos], axis=1)
                o = np.array([obs[(a, s)][mt] - obs[(b, s)][mt] for s in pos])
                sb = D @ xc / np.sum(xc ** 2)
                rows.append(dict(contrast=cid, metric=mt, stat="slope of diff per ln(size)", value=float(o @ xc / np.sum(xc ** 2)),
                                 ci_lo=np.percentile(sb, 2.5), ci_hi=np.percentile(sb, 97.5), p_raw=boot_p(sb)))
                if low:
                    li = [pos.index(s) for s in low]
                    lm = D[:, li].mean(axis=1)
                    rows.append(dict(contrast=cid, metric=mt, stat=f"mean diff over sizes<= {args.low_max}",
                                     value=float(o[li].mean()), ci_lo=np.percentile(lm, 2.5),
                                     ci_hi=np.percentile(lm, 97.5), p_raw=boot_p(lm)))
        summ = pd.DataFrame(rows)
        summ["p_holm"] = np.nan
        for (mt, st), idx in summ.groupby(["metric", "stat"]).groups.items():
            summ.loc[idx, "p_holm"] = holm(summ.loc[idx, "p_raw"].values)
        summ["sig_holm"] = summ["p_holm"] < args.alpha
        summ.to_csv(os.path.join(args.out_dir, "trend_and_lowresource.csv"), index=False)

    eq = pd.DataFrame()
    if pos:
        big = max(pos)
        rows = []
        for cid, a, b in CONTRASTS:
            for mt in metrics:
                d = boot[(a, big)][mt] - boot[(b, big)][mt]
                lo, hi = np.percentile(d, 5), np.percentile(d, 95)
                rows.append(dict(contrast=cid, size=big, metric=mt, diff=obs[(a, big)][mt] - obs[(b, big)][mt],
                                 ci90_lo=lo, ci90_hi=hi, margin=args.margin,
                                 equivalent=bool(lo > -args.margin and hi < args.margin)))
        eq = pd.DataFrame(rows)
        eq.to_csv(os.path.join(args.out_dir, "equivalence_TOST.csv"), index=False)

    if len(sizes) >= 2 and pos:
        plot_curves(args, obs, boot, per_seed, sizes, os.path.join(args.out_dir, "learning_curve.png"))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"model={args.model} testset={args.testset} items={len(g)} sizes={sizes} "
          f"seeds per size={ {s: seeds_of[s] for s in sizes} }")
    if all(len(v) == 1 for v in seeds_of.values()):
        print("NOTE: single seed -> CIs reflect test-set sampling only, not training-seed variance.")
    print("\n=== Cells ===")
    print(cells_tab[["pivot", "size", "n_seeds", "macro_f1", "macro_f1_ci_lo", "macro_f1_ci_hi", "acc"]].round(4).to_string(index=False))
    print("\n=== Per-size contrasts (macro-F1 and accuracy) ===")
    print(per[["contrast", "size", "metric", "diff", "ci_lo", "ci_hi", "p_raw", "p_holm", "sig_holm", "seeds_same_sign"]]
          .round(4).to_string(index=False))
    if len(summ):
        print("\n=== Trend / low-resource benefit ===")
        print(summ.round(4).to_string(index=False))
    else:
        print("\n(No trend test: needs at least two sizes above 0.)")
    if len(eq):
        print(f"\n=== Equivalence at n={max(pos)} (margin +/-{args.margin}) ===")
        print(eq.round(4).to_string(index=False))
    if len(sizes) < 2:
        print("(No learning-curve figure: needs at least two sizes.)")
    print(f"\nSaved to {args.out_dir}/")


if __name__ == "__main__":
    main()
