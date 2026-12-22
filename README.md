# CO3029 Assignment: Reading-Priority Recommendation

This repository holds the code for our submission to the Kaggle competition [Assignment Data Mining - 261](https://www.kaggle.com/competitions/assignment-data-mining-261). The method ranks 596 candidate papers for one researcher with a rank blend of Ridge regression and multinomial logistic regression, then sets the lowest 37.5% to priority 0.

| Item | Value |
| --- | --- |
| Selected submission | `submissions/submitted.csv` |
| Public leaderboard score | 0.62252 |
| Local validation score | 0.6095 (mean over 200 random 298-paper subsets of non-ICLP training papers) |
| Kaggle team name | TODO |
| Report | TODO (link) |

## 1. Input files and external data

| File | Source | Notes |
| --- | --- | --- |
| `data/train.csv` | Kaggle competition data | 2,494 papers with `Label` 1 to 5 |
| `data/Test.csv` | Kaggle competition data | 596 papers. Authors and some titles carry no quotes, so `src/load.py` parses each row by locating the venue and year fields |
| `data/Submission.csv` | Kaggle competition data | Sample submission (all priorities 0); we use it only for the ID order |
| `ext/glove100.gz` | [gensim-data release `glove-wiki-gigaword-100`](https://github.com/RaRe-Technologies/gensim-data/releases/tag/glove-wiki-gigaword-100) | Pretrained GloVe vectors (Pennington et al., 2014), 100 dimensions, 400,000 words, 134 MB |

Download the three CSV files from the competition's Data tab (Download All) and unzip them into `data/`. The competition license (CC BY-NC-SA 4.0) does not let us redistribute them here. To read them from another folder, set the `DM_DATA` environment variable.

We use no test labels, no paper IDs as features, and no data beyond the files above.

## 2. Environment

We tested with:

| Package | Version |
| --- | --- |
| Python | 3.13 |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| lightgbm | 4.7.0 (comparison model only) |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Random seeds.** Cross-validation folds use `RepeatedStratifiedKFold(random_state=42)`. Evaluation subsets use `numpy.random.default_rng(0)` (and `default_rng(1)` for the score spread in `analysis.py`). LightGBM and k-means use `random_state=0`. The final model (`make_submission.py`) contains no randomness.

## 3. Reproduce the selected submission

```bash
cd src
python download_glove.py      # about 10 seconds; skips the download if ext/glove100.gz exists
python emb.py                 # builds outputs/emb_tr.npy and outputs/emb_te.npy
python make_submission.py     # writes outputs/submission.csv
python compare.py             # compares it with submissions/submitted.csv
```

`make_submission.py` fits both models on all 2,494 training papers, blends their ranks, zeroes the lowest 37.5% and writes `id,priority` with priorities in (0, 10]. It also checks that the file has 596 unique IDs and no negative or missing values.

**About exact matches.** On the machine that produced our submission, `make_submission.py` reproduces `submissions/submitted.csv` byte for byte. Other CPUs and BLAS builds change the model predictions in their last digits, and because the blend averages two rankings, many papers share a rank, so a tiny change can move a paper across a tie. `compare.py` reports how close a rebuild comes: the share of identical priorities, the share of identical keep or drop decisions, and the Spearman rank correlation. Every validation number in Section 4 stays the same across the two machines we tried, to three decimals.

## 4. Local validation

```bash
cd src
python cv.py       # baselines (random, venue mean) and first linear models
python cv2.py      # Ridge grid, nearest neighbours, LightGBM; saves outputs/oof2.npy
python blend.py    # logistic regression with embeddings and the rank blends
python exp3.py     # k-means cluster features, keyword flags, two-stage cutoff
python eda.py      # report sections 2 and 3: data analysis, term weights, author means, perfect-order score
python analysis.py # report section 5: cutoff sweep, recall by rating and venue, failure cases, score spread
```

Run `cv2.py` and `blend.py` before `analysis.py`, which reads `outputs/oof2.npy`.

**Procedure.** `src/metric.py` reimplements the official metric, including the tie rule (ascending ID as text). Each model produces out-of-fold predictions from 5-fold stratified cross-validation repeated twice (three times in `cv.py`). We draw 200 random subsets of 298 non-ICLP training papers (the test set has no ICLP papers), apply the cutoff inside each subset, and report the mean score with relevance Q and coverage R. Each script tries cutoffs from 0% to 50% and prints the best.

**Expected results:**

| Model | Local score | Best share at priority 0 |
| --- | --- | --- |
| Random order | 0.490 | 0% |
| Venue mean | 0.529 | 0% |
| LightGBM on embeddings + metadata | 0.567 | 30% |
| Nearest neighbours on embeddings | 0.568 | 20% |
| Logistic regression (C 2.0) | 0.607 | 35% |
| Ridge regression (alpha 3.0, embeddings) | 0.609 | 40% |
| **Final blend** | **0.610** | **37.5%** |

The same model scores between 0.576 and 0.641 across random 298-paper subsets (5th to 95th percentile), so differences below 0.01 do not separate models.

## 5. Repository layout

```
data/          competition CSVs (git ignores them)
ext/           GloVe vectors (git ignores them)
outputs/       generated embeddings, out-of-fold predictions, submission.csv (git ignores them)
submissions/   the exact CSV we submitted to Kaggle
src/
  paths.py            shared folder locations
  load.py             robust loader for the malformed Test.csv
  features.py         TF-IDF, author, venue and metadata features
  emb.py              IDF-weighted GloVe title embeddings
  metric.py           official metric and subset simulation
  cv.py, cv2.py, blend.py, exp3.py   validation experiments
  eda.py, analysis.py                figures and tables in the report
  make_submission.py  final model
  compare.py          compares a rebuilt submission with the submitted one
  download_glove.py   fetches the GloVe vectors
```

## 6. Hardware, runtime and limitations

- **Hardware.** 2-core x86 CPU (Intel Xeon, 2.1 GHz), 7 GB RAM, no GPU.
- **Runtime.** `emb.py` takes about 20 seconds and `make_submission.py` about 5 seconds. The four validation scripts take about 4 minutes together; `eda.py` and `analysis.py` take a few seconds each.
- **Limitations.** The model sees only titles, authors, venue and year, so it confuses papers whose titles share words with liked topics (for example probabilistic verification against probabilistic logic programming). The cutoff assumes the hidden test halves contain a share of worthwhile papers similar to our validation pool. Floating-point differences across machines can move a few near-tied papers (Section 3).
