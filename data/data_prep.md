# Data preparation: Hinglish, Taglish and English sentiment classification

This document describes how the data for the sentiment-classification (SC) experiments is prepared: which datasets are used, what is cleaned, and how the balanced train / validation / test / pilot sets are drawn. It follows `data_prep.py` and `make_splits.py`.

Task: 3-way sentiment classification. Labels are always `0 = negative`, `1 = neutral`, `2 = positive`.

## 1. Pipeline at a glance

```
Hugging Face Hub                                   (internet needed)
   |  data_prep.py   download, merge original splits, clean
   v
data_clean/hinglish.csv, taglish.csv, english.csv  (full cleaned data, no split)
   |  make_splits.py   balanced sampling, fixed seed
   v
data_splits/<language>_<split>.csv                 (train / validation / test / pilot per language)
   |  run_eval.py      zero-shot and LoRA runs
   v
results/<model>_<experiment>/preds_<testset>.csv
   |  analyze_preds.py   tokenization analysis
   v
analysis/*.csv
```

Splitting is deliberately a separate step: `data_prep.py` keeps everything it can use, and `make_splits.py` draws only the subset each experiment needs.

## 2. Datasets

| | Hinglish (Hindi-English) | Taglish (Tagalog-English) | English (baseline) |
|---|---|---|---|
| Hub id | `RTT1/SentiMix` | `jjjardev/tagasenti` | `cardiffnlp/tweet_eval`, config `sentiment` |
| Origin | SemEval-2020 Task 9 (SentiMix) tweets | Multi-domain Tagalog/Taglish sentiment set (single-author release, v6) | TweetEval benchmark; its sentiment task comes from SemEval-2017 Task 4 tweets |
| Original size | 20,000 tweets: 14,000 train, 3,000 validation, 3,000 test | 35,686 rows, one `train` split on the Hub | train 45,615 rows (Hub metadata); test reported as 12,284 tweets by a third-party paper; validation size not checked |
| Labelled rows we can use | 17,000 (train + validation) | all rows (before cleaning) | all splits (labelled), merged |
| Text / label | token-per-row CoNLL text, parsed by us | `sentence` / `label` (already 0/1/2) | `text` / `label` (named classes `negative`, `neutral`, `positive`) |
| Licence shown | OpenRAIL on the Hub page; underlying SemEval terms not checked | CC BY-SA 4.0 (GitHub README) | not checked |

Facts worth stating in the paper:

- **SentiMix** is stored on the Hub as plain text, one token per row. A tweet starts with a header line `meta<TAB><id><TAB><sentiment>`, followed by lines `<token><TAB><language tag>`. `data_prep.py` rebuilds one text per tweet by joining the tokens with spaces. Cite the shared task (Patwa et al., 2020, SemEval-2020 Task 9) and check the exact reference yourself.
- **The SentiMix test split is not used.** Published descriptions of the data say that the test tweets are distributed without labels. On the Hub, the test split shows a separate `Uid,Sentiment` list instead of labelled `meta` lines, so the parser skips it. We therefore have 17,000 labelled Hinglish tweets and draw all splits from them.
- **TagaSenti** is one author's dataset. Its README says it has about 35K sentences and includes roughly 10K targeted adversarial rows (sarcasm, negation, idiom) added over four generations. The data has no column that marks those rows or the domain of a sentence, so they cannot be separated later. There is no official test split on the Hub; ours are our own random draws.
- **TweetEval (English)** is a benchmark of seven tweet-classification tasks, one of them sentiment (negative / neutral / positive). Cite TweetEval (Barbieri et al., 2020, Findings of EMNLP) and the original shared task (SemEval-2017 Task 4, Rosenthal et al., 2017); check both references yourself. The English set is a monolingual reference: it shows how the same models and the same method perform when the text is not code-mixed. Like SentiMix, it consists of tweets, so the register is closer to Hinglish than to Taglish.
- **Why not GLUECoS for Hinglish.** `load_dataset("gluecos", ...)` fails because that id does not exist on the Hub. The GLUECoS repository does hold an English-Hindi sentiment task, but it ships only lists of IDs (10,080 train, 1,260 validation, 1,261 test). The texts must be fetched from the SAIL 2017 archive (`download_data.sh`), and the preprocessing script sets every test label to `neutral`. SentiMix needs no extra download, has real labels, and is large enough for the planned sizes.

## 3. Cleaning (`data_prep.py`)

For all three datasets:

1. Merge all original splits into one table (we re-split ourselves later).
2. Convert labels to 0/1/2. If the Hub stores labels as named classes (as TweetEval does), the script reads the class names, so it never assumes what 0/1/2 mean. Plain integer labels are assumed to already be 0/1/2 (TagaSenti).
3. Strip whitespace, drop empty texts and unknown labels.
4. Remove exact duplicate texts (keeps the first). This prevents the same sentence from landing in two splits.

Hinglish extra step: parse the token-per-row format into one text per tweet.

Counts observed so far:

| | before cleaning | after cleaning |
|---|---|---|
| Taglish | 35,686 rows | 34,944 rows (742 duplicates or empty rows removed) |
| Hinglish | 17,000 tweets parsed | 16,999 tweets |
| English | not yet seen | not yet seen |

The Hinglish label counts after cleaning are neutral 6,392, positive 5,615 and negative 4,992. They match the official SemEval training and validation statistics (neutral 5,264 + 1,128, negative 4,102 + 890, positive 4,634 + 982), apart from one positive duplicate that was removed. This is good evidence that `RTT1/SentiMix` is the SemEval data.

## 4. Balanced sampling (`make_splits.py`)

Per language, the script draws non-overlapping subsets with equal numbers of each label.

| Split | Hinglish | Taglish | English |
|---|---|---|---|
| train | 9,000 (3,000 per label) | 1,800 (600 per label) | 9,000 (3,000 per label) |
| validation | 900 (300 per label) | 900 (300 per label) | 900 (300 per label) |
| test | 900 (300 per label) | 900 (300 per label) | 900 (300 per label) |
| pilot | 50 (17 / 17 / 16) | 50 (17 / 17 / 16) | 50 (17 / 17 / 16) |

The English sizes are set to match Hinglish. The `SIZES` block at the top of `make_splits.py` is the single place where they are defined.

- **Pilot sets** are for quick code tests. They are drawn from rows not used in train, validation or test, so they never overlap with them. Fifty items cannot be split evenly over three labels, hence 17/17/16.
- **How it draws:** each label's rows are shuffled once with seed 42, then split into consecutive chunks, one per split. Rows are shuffled again inside each split.
- **Requirement:** each label needs at least (sum of the sizes) / 3 rows: 3,617 for Hinglish and English, 1,217 for Taglish. Hinglish has at least 4,992 of every label. The English and Taglish label counts still have to be read from the output of `data_prep.py`. For English, negative is the smallest class to watch, because the SemEval-2017 data is imbalanced, with fewer negative than positive or neutral tweets. If a label is too small, the script scales all sizes down by the same factor and prints a warning, so the sets stay balanced.
- **Built-in checks:** every split contains all three labels, and no text appears in two splits of the same language.
- **Reproducibility:** the same cleaned files and seed give the same rows. The splits are random, so the train and test sets are not "natural" distributions; balance is imposed by us.

## 5. Output files and columns

`data_clean/hinglish.csv`, `data_clean/taglish.csv`, `data_clean/english.csv`: columns `text, label, lang`.

`data_splits/` holds `<language>_train.csv`, `<language>_validation.csv`, `<language>_test.csv` and `<language>_pilot.csv` for `hinglish`, `taglish` and `english`. `run_eval.py` reads only `text` and `label`.

## 6. How to run

Packages: `pip install datasets pandas` (the later steps also need `scikit-learn`, `transformers`, `peft`, `torch`).

```bash
export PROJ_DIR=/proj/<your_project>/<your_user>/sentiment   # Uppmax: project storage, not the home folder
python data_prep.py      # needs internet: on Uppmax use the LOGIN node
python make_splits.py    # no internet needed
```

- **Notebook / VS Code:** both scripts use `# %%` cell markers, so each block runs as a cell. Set `PROJ_DIR` before the first cell, for example `os.environ["PROJ_DIR"] = r"E:\path\to\project"`.
- **Uppmax compute nodes** have no internet. Download once on the login node, and set `HF_DATASETS_OFFLINE=1` in batch jobs.
- **Environment used so far:** `datasets` 4.8.5 and `pandas` 3.0.3. The `TqdmWarning: IProgress not found` message is harmless (`pip install ipywidgets` removes it).

## 7. Status of the checks

| Item | Status |
|---|---|
| Hinglish parsing, row and label counts | confirmed on the real download (see section 3) |
| Taglish load, columns, cleaning count | confirmed on the real download |
| Taglish label counts | not yet seen: check that each label has at least 1,217 rows |
| English load, label names, cleaning count, label counts | not yet seen: check that each label has at least 3,617 rows |
| `make_splits.py` on real data | tested on mock data with realistic label counts; real output not yet seen |

## 8. Limitations to report

- Hinglish is SentiMix (Twitter, SemEval-2020 Task 9), not GLUECoS. State the source and the exclusion of the unlabelled test split.
- Taglish mixes domains and includes adversarial rows that cannot be identified in the data. It contains no language annotation, so the degree of code-mixing cannot be measured from the data itself.
- The three datasets come from different sources, years and annotation procedures. The English set (TweetEval, SemEval-2017 tweets) and Hinglish (SemEval-2020 tweets) are both Twitter data, while Taglish is multi-domain. Differences in scores between languages therefore mix language, domain and dataset effects. Say so when comparing.
- Check how the English tweets are preprocessed (for example whether user names and links are replaced by placeholders), and note any style difference from the SentiMix text.
- Subsets are balanced by sampling, so the label distribution differs from the original data.
- Exact duplicate texts are removed, but near-duplicates (for example retweets with small changes) are not.
- Each language is split independently, so test sentences are never in the training data of the same language. The three datasets are different corpora, so there is no overlap between languages by construction.
