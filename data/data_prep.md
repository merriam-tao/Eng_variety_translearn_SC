# Data preparation: Hinglish, Taglish and English sentiment classification

This document describes how the data for the sentiment-classification (SC) experiments is prepared: which datasets are used, what is cleaned, and how the balanced train / validation / test / pilot sets are drawn. All of it is done in one notebook, `sc_data_prep.ipynb`.

Task: 3-way sentiment classification. Labels are always `0 = negative`, `1 = neutral`, `2 = positive`.

## 1. Pipeline at a glance

```
Hugging Face Hub                                   (internet needed)
   |  sc_data_prep.ipynb, Part 1   download, merge original splits, clean
   v
data_clean/<language>_sc.csv                       (full cleaned data, no split)
   |  sc_data_prep.ipynb, Part 2   balanced sampling, fixed seed
   v
data_splits/<language>_<split>.csv                 (train / validation / test / pilot per language)
   |  run_eval.py      zero-shot and LoRA runs
   v
results/<model>_<experiment>/preds_<testset>.csv
   |  analyze_preds.py   tokenization analysis
   v
analysis/*.csv
```

Splitting is deliberately a separate part: Part 1 keeps everything it can use, and Part 2 draws only the subset each experiment needs. All paths are relative to the repository root.

## 2. Datasets

| | Hinglish (Hindi-English) | Taglish (Tagalog-English) | English (baseline) |
|---|---|---|---|
| Hub id | `RTT1/SentiMix` | `jjjardev/tagasenti` | `cardiffnlp/tweet_eval`, config `sentiment` |
| Origin | SemEval-2020 Task 9 (SentiMix) tweets | Multi-domain Tagalog/Taglish sentiment set (single-author release, v6) | TweetEval benchmark; its sentiment task comes from SemEval-2017 Task 4 tweets |
| Original size | 20,000 tweets: 14,000 train, 3,000 validation, 3,000 test (token-per-row text: 393,560 / 84,678 / 87,363 rows) | 35,686 rows, one `train` split on the Hub | 59,899 tweets: 45,615 train, 12,284 test, 2,000 validation |
| Labelled rows we can use | 17,000 (train + validation) | all 35,686 | all 59,899 (every split is labelled) |
| Text / label | token-per-row CoNLL text, parsed by us | `sentence` / `label` (already 0/1/2) | `text` / `label` (named classes `negative`, `neutral`, `positive`) |
| Licence shown | OpenRAIL on the Hub page; underlying SemEval terms not checked | CC BY-SA 4.0 (GitHub README) | not checked |

Facts worth stating in the paper:

- **SentiMix** is stored on the Hub as plain text, one token per row. A tweet starts with a header line `meta<TAB><id><TAB><sentiment>`, followed by lines `<token><TAB><language tag>`. The notebook rebuilds one text per tweet by joining the tokens with spaces and drops the language tags. Cite the shared task (Patwa et al., 2020, SemEval-2020 Task 9) and check the exact reference yourself.
- **The SentiMix test split is not used.** Published descriptions of the data say that the test tweets are distributed without labels. On the Hub, the test split starts with a `Uid,Sentiment` list instead of labelled `meta` lines, so the parser finds no tweet there. We therefore have 17,000 labelled Hinglish tweets and draw all splits from them.
- **TagaSenti** is one author's dataset. Its README says it has about 35K sentences and includes roughly 10K targeted adversarial rows (sarcasm, negation, idiom) added over four generations. The data has no column that marks those rows or the domain of a sentence, so they cannot be separated later. There is no official test split on the Hub; ours are our own random draws.
- **TweetEval (English)** is a benchmark of seven tweet-classification tasks, one of them sentiment (negative / neutral / positive). Cite TweetEval (Barbieri et al., 2020, Findings of EMNLP) and the original shared task (SemEval-2017 Task 4, Rosenthal et al., 2017); check both references yourself. The English set is a monolingual reference: it shows how the same models and the same method perform when the text is not code-mixed. Like SentiMix, it consists of tweets, so the register is closer to Hinglish than to Taglish.
- **Why not GLUECoS for Hinglish.** `load_dataset("gluecos", ...)` fails because that id does not exist on the Hub. The GLUECoS repository does hold an English-Hindi sentiment task, but it ships only lists of IDs (10,080 train, 1,260 validation, 1,261 test). The texts must be fetched from the SAIL 2017 archive (`download_data.sh`), and the preprocessing script sets every test label to `neutral`. SentiMix needs no extra download, has real labels, and is large enough for the planned sizes.

## 3. Cleaning (Part 1 of the notebook)

For all three datasets:

1. Merge all original splits into one table (we re-split ourselves in Part 2).
2. Convert labels to 0/1/2. TweetEval stores named classes, and the notebook asserts that their order is `negative, neutral, positive`, so a different order would fail loudly. For TagaSenti the integer labels are assumed to already be 0/1/2. SentiMix labels are read as words from the `meta` lines.
3. Drop missing labels and duplicate texts (keeps the first). Dropping duplicates prevents the same sentence from landing in two splits. For Taglish and Hinglish, the text is also stripped of surrounding whitespace and empty texts are dropped; the English step drops missing labels and duplicates only.

Hinglish extra step: parse the token-per-row format into one text per tweet.

Counts from the real run:

| | before cleaning | after cleaning |
|---|---|---|
| Taglish | 35,686 rows | 34,944 rows (742 removed) |
| Hinglish | 17,000 tweets parsed | 16,999 tweets (1 removed) |
| English | 59,899 tweets | 59,870 tweets (29 removed) |

Rows per label after cleaning:

| | negative | neutral | positive |
|---|---|---|---|
| Hinglish | 4,992 | 6,392 | 5,615 |
| Taglish | 13,007 | 11,492 | 10,445 |
| English | 11,375 | 27,461 | 21,034 |

The Hinglish label counts match the official SemEval training and validation statistics (neutral 5,264 + 1,128, negative 4,102 + 890, positive 4,634 + 982), apart from one positive duplicate that was removed. This is good evidence that `RTT1/SentiMix` is the SemEval data.

## 4. Balanced sampling (Part 2 of the notebook)

Per language, the notebook draws non-overlapping subsets with equal numbers of each label.

| Split | Hinglish | Taglish | English |
|---|---|---|---|
| train | 9,000 (3,000 per label) | 1,800 (600 per label) | 9,000 (3,000 per label) |
| validation | 900 (300 per label) | 900 (300 per label) | 900 (300 per label) |
| test | 900 (300 per label) | 900 (300 per label) | 900 (300 per label) |
| pilot | 50 (17 / 17 / 16) | 50 (17 / 17 / 16) | 50 (17 / 17 / 16) |

The English sizes are set to match Hinglish. The `SIZES` dictionary at the top of Part 2 is the single place where all sizes are defined.

- **Pilot sets** are for quick code tests. They are drawn from rows not used in train, validation or test, so they never overlap with them. Fifty items cannot be split evenly over three labels, hence 17/17/16.
- **How it draws:** each label's rows are shuffled once with seed 42, then split into consecutive chunks, one per split. Rows are shuffled again inside each split.
- **Requirement:** each label needs at least (sum of the sizes) / 3 rows: 3,617 for Hinglish and English, 1,217 for Taglish. All datasets meet this with room to spare (the smallest label has 4,992 rows in Hinglish, 10,445 in Taglish and 11,375 in English). No scaling warning appeared in the run. If a label were too small, the notebook would scale all sizes down by the same factor and print a warning, so the sets stay balanced.
- **Built-in checks:** every split contains all three labels, and no text appears in two splits of the same language. The notebook stops with an error otherwise.
- **Reproducibility:** the same cleaned files and seed give the same rows. The order of the splits inside `SIZES` decides which rows each split receives, so do not reorder them if you want to reproduce earlier results. The splits are random, so the train and test sets are not "natural" distributions; balance is imposed by us.

## 5. Output files and columns

`data_clean/hinglish_sc.csv`, `data_clean/taglish_sc.csv`, `data_clean/english_sc.csv`: columns `text, label, lang`.

`data_splits/` holds `<language>_train.csv`, `<language>_validation.csv`, `<language>_test.csv` and `<language>_pilot.csv` for `hinglish`, `taglish` and `english` (12 files, columns `text, label, lang`). `sc_llm_eval.py` reads only `text` and `label`.

## 6. How to run

Packages: `pip install datasets pandas` plus a Jupyter front end such as VS Code or `jupyter`. `ipywidgets` is optional (it removes the harmless `TqdmWarning: IProgress not found` message). The later steps also need `scikit-learn`, `transformers`, `peft` and `torch`.

1. Open `sc_data_prep.ipynb` from the repository root and run all cells from top to bottom. Part 1 needs internet access.
2. To keep data somewhere else, set the environment variable `PROJ_DIR` before starting the notebook. The Hugging Face download cache (`hf_cache/`) is created there too, so add `hf_cache/` to `.gitignore`. Decide whether you commit `data_clean/` and `data_splits/`, and check that the licences of the datasets allow redistribution.
3. On a cluster such as Uppmax, use project storage for `PROJ_DIR` (home quotas are small). Compute nodes have no internet: run Part 1 once on a node with internet, and set `HF_DATASETS_OFFLINE=1` in later jobs. Part 2 needs no internet.

Environment used so far: `datasets` 4.8.5 and `pandas` 3.0.3.

## 7. Status of the checks

| Item | Status |
|---|---|
| Downloads, parsing, cleaning counts for all three datasets | confirmed on the real download (section 3) |
| Label counts and the size requirement | confirmed: every label has enough rows (section 4) |
| Balanced splits | confirmed: every split has equal labels, the pilot sets are 17 / 17 / 16, no scaling needed |
| Licences of SentiMix (underlying SemEval terms) and TweetEval | not checked |
| Citation details (SemEval-2020 Task 9, SemEval-2017 Task 4, TweetEval) | to be verified by the authors |

## 8. Limitations to report
- Taglish mixes domains and includes adversarial rows that cannot be identified in the data. It contains no language annotation, so the degree of code-mixing cannot be measured from the data itself.
- The three datasets come from different sources, years and annotation procedures. The English set (TweetEval, SemEval-2017 tweets) and Hinglish (SemEval-2020 tweets) are both Twitter data, while Taglish is multi-domain. Differences in scores between languages therefore mix language, domain and dataset effects.
- The text styles differ. In the printed samples, TweetEval replaces user names with the placeholder `@user`, while the SentiMix tweets keep the real handles (written as `@ name`, because the text was tokenized). 
- Subsets are balanced by sampling, so the label distribution differs from the original data. The English data is strongly imbalanced originally (neutral 27,461, positive 21,034, negative 11,375).
- Exact duplicate texts are removed, but near-duplicates (for example retweets with small changes) are not.
- Each language is split independently, so test sentences are never in the training data of the same language. The three datasets are different corpora, so there is no overlap between languages by construction.
