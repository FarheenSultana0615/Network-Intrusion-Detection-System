# Network Intrusion Detection on NSL-KDD (SVM and ANN)

A Tkinter app and experiment scripts that classify NSL-KDD connections into five categories:
**normal, DoS, Probe, R2L, U2R**. This is a rework of the original `IDS.py`, which had an evaluation
problem (see "What was wrong with the original"). The headline result changes from "98%
accuracy" to **about 75–77% test accuracy and 0.52–0.60 macro-F1** on the official test file.
Those are the numbers that describe how the models behave on new traffic.

## What was wrong with the original

| Issue in the original `IDS.py` | Effect |
|---|---|
| ANN accuracy came from `model.evaluate(X_train, y_train)` | A training-set number, not a generalization number |
| Random 80/20 split of `KDDTrain+` only; `KDDTest+` never used | Test rows come from the same distribution as training rows |
| `SelectKBest(...).fit_transform(X_test, y_test)` | Feature selection fit on the test set using test labels (leakage) |
| SVM selected features, then trained and predicted on the *unselected* matrices | The selection step had no effect on the SVM |
| Non-numeric columns (protocol, service, flag) dropped | Information thrown away |
| Binary normal/anomaly label only | Hides that rare attack classes are barely detected |
| "Detect" button predicted on raw, unprocessed data and printed rows from `X_test` | Output unrelated to the uploaded file |

I could not see the original run's output, so I can't confirm where the 98.46% figure came from. If it was the
ANN accuracy, the code above shows it was measured on the training set. In the redo, the same kind of
measurement gives 95–99.5% (train) against 75–77% (test), so that is the size of the gap.

## What this version does

1. Uses the official `KDDTrain+.txt` for training and `KDDTest+.txt` for evaluation only.
2. One-hot encodes `protocol_type`, `service`, `flag`; min-max scales numeric columns; selects 30 features with chi2.
   Every one of these steps is **fit on the training file only**. Categories unseen in training become all-zero.
3. Maps the 39 attack names to five categories (`src/pipeline.py`, `ATTACK_CATEGORY`).
4. Compares three imbalance strategies for both SVM (RBF) and ANN (MLP, 64-32 hidden units):
   - `none`
   - `class_weight`: "balanced" weights (`SVC(class_weight="balanced")`; per-sample weights for the MLP)
   - `oversample`: random duplication of minority-class training rows up to 10,000 each (U2R goes 52 → 10,000)
5. Reports precision, recall and F1 per class, macro-F1, and confusion matrices. Nothing is tuned on the test set.

## Layout

```
IDS.py                  GUI (uses src/pipeline.py)
src/pipeline.py         loading, label mapping, preprocessing, imbalance strategies, models
src/run_experiments.py  runs one (model, strategy) job: python src/run_experiments.py SVM none
src/summarize.py        builds results/summary.md and results/recall_by_class.png
src/openset.py          open-set layer: novelty scores, calibration, abstention, OpenSetDetector
src/run_openset.py      runs the open-set experiments (python src/run_openset.py 0 1 2)
src/check_threshold_sensitivity.py  diagnostic for the TPR@5%FPR cliff described below
src/render_openset_readme.py  regenerates the open-set README section from results/openset/
src/verify_readme.py    checks README numbers against results/ (run before every push)
data/                   KDDTrain+.txt, KDDTest+.txt
results/                per-run metrics, confusion matrices, summary tables, figure
NOTE.pdf                two-page write-up of the findings
```

## Setup and run

```
pip install -r requirements.txt     # scikit-learn >= 1.7 (MLP sample_weight support)
python src/run_experiments.py SVM none        # repeat for SVM/ANN x none/class_weight/oversample
python src/summarize.py
python IDS.py                                 # GUI
```

The data files are the standard NSL-KDD splits (Canadian Institute for Cybersecurity); the copies used
here came from a public GitHub mirror (`defcom17/NSL_KDD`). The SVM jobs are slow on one CPU core
(on the order of 10–20 minutes each here, measured while sharing the core, so only a rough guide).

## Results (test set = KDDTest+, 22,544 rows)

ANN rows are means over 3 seeds; the SVM is deterministic (1 run). **The ANN rows use a 60-epoch MLP that does not fully converge** (scikit-learn warns about this); the open-set section below uses an early-stopped, converged MLP, so ANN numbers differ between the two sections.

| Model | Strategy | Train acc | Test acc | Test macro-F1 | R2L recall | U2R recall | U2R precision |
|---|---|---|---|---|---|---|---|
| SVM | none | 0.985 | 0.748 | 0.516 | 0.106 | 0.015 | 0.500 |
| SVM | class_weight | 0.951 | 0.765 | 0.600 | 0.259 | 0.463 | 0.144 |
| SVM | oversample | 0.979 | 0.760 | 0.604 | 0.218 | 0.448 | 0.224 |
| ANN | none | 0.995 | 0.766 | 0.542 ± 0.010 | 0.179 | 0.045 | 0.519 |
| ANN | class_weight | 0.982 | 0.771 | 0.591 ± 0.016 | 0.227 | 0.433 | 0.245 |
| ANN | oversample | 0.993 | 0.772 | 0.583 ± 0.017 | 0.185 | 0.229 | 0.228 |

Full per-class precision, recall and F1 are in `results/summary.md`; the recall chart is `results/recall_by_class.png`.

**What changes for the rare classes**
- With no handling, U2R is almost never detected (recall 1.5% for the SVM, 4.5% for the ANN; the test set has 67 U2R rows) and R2L recall is 11–18%.
- Class weights and oversampling raise U2R recall to roughly 20–46% and R2L recall by about 1–15 points (largest for the SVM), and macro-F1 by 4–9 points. DoS and normal barely move.
- The price is precision: U2R precision falls from about 0.5 to 0.14–0.25, so most U2R alerts become false alarms.
- Class weights and oversampling are indistinguishable within seed noise for the ANN, and 0.600 vs 0.604 for the SVM.
- 686 of the 2,885 R2L test rows (24%) come from attack types that never appear in training. Recall on those is about 0 in every configuration. No imbalance fix helps with attacks the model has never seen.

<!-- OPENSET:START (generated by src/render_openset_readme.py; do not edit by hand) -->
## Open-set extension: attack types the model has never seen

`KDDTest+` has 22,544 rows. 3,750 of them (16.6%) come from 17 attack types that never
appear in `KDDTrain+`. This section asks whether the detector can notice such traffic. Three novelty scores are compared:
ANN max-softmax, Isolation Forest, and Mahalanobis distance to the nearest class mean. The ANN's confidence is also
calibrated with temperature scaling and used for abstention.

**Protocol.** 80% of `KDDTrain+` trains the ANN and the scorers. The other 20% (a validation slice) is used only to fit the
temperature and to set each alarm threshold at the 95th percentile of its own scores. `KDDTest+` is never used to choose a
threshold. The ANN here is an early-stopped MLP (stopped after 45, 33, 45 epochs in the
3 seeds; the 300-epoch cap was never reached), so it differs from the 60-epoch MLP in the main tables and the ANN
numbers in the two sections are not directly comparable. Results are means over 3 seeds
(`python src/run_openset.py 0 1 2`).

**How to read AUROC.** AUROC here is the probability that a randomly chosen unseen-type row gets a *higher* novelty score
than a randomly chosen comparison row (for the ANN, novelty = 1 − confidence). 0.5 is chance and 1.0 is perfect separation.
**Values below 0.5 mean the ordering is inverted: unseen-type rows receive *higher confidence* than the comparison rows.**

### Alarms with thresholds set on held-out training data

| Alarm | Seen test rows flagged | Unseen rows flagged | Unseen R2L flagged | Accuracy on unflagged rows |
|---|---|---|---|---|
| Isolation Forest | 4.4% | 39.4% | 0.0% | 0.767 |
| Mahalanobis | 6.7% | 45.4% | 12.1% | 0.808 |
| Max-softmax (ANN) | 10.3% | 36.5% | 11.6% | 0.814 |
| Mahalanobis OR max-softmax | 14.1% | 57.7% | 17.7% | 0.848 |

Alarms catch about 37%–45% of unseen-type rows
at 4%–10% false alarms on seen-type rows. Seed-to-seed spread is largest for max-softmax
(unseen flagged 36.5% ± 8.3%). Mahalanobis does not use the ANN, so its small spread
reflects only the validation split.

| Score | AUROC: unseen vs all seen rows | AUROC: unseen vs seen-type attacks only | AUROC: unseen R2L vs all seen rows |
|---|---|---|---|
| Isolation Forest | 0.820 ± 0.008 | 0.700 ± 0.013 | 0.595 ± 0.011 |
| Mahalanobis | 0.878 ± 0.000 | 0.820 ± 0.000 | 0.810 ± 0.003 |
| Max-softmax (ANN) | 0.808 ± 0.027 | 0.783 ± 0.022 | 0.769 ± 0.034 |

### Caveat 1: the unseen-R2L result is dominated by two attack types

`snmpguess` and `snmpgetattack` account for 509 of the 686 unseen R2L test rows (74%).
The ANN labels 98.6% of those rows "normal" with mean confidence 0.995, and the Mahalanobis alarm flags
0.0% of them. Without them, the remaining 177 unseen R2L rows (`httptunnel` (133), `named` (17), `sendmail` (14), `xlock` (9), `xsnoop` (4); `httptunnel` is 75% of them) are
flagged 46.9% by Mahalanobis and 38.6% by max-softmax. The low overall unseen-R2L figures
(12.1% and 11.6%) are therefore evidence about these two attack types, not a general property of R2L or of unseen
attacks; with 177 rows from five types, mostly one, the rest of unseen R2L cannot support a broader claim either.

### Caveat 2: "unseen" is confounded with test-file shift

KDDTest+ differs from the training distribution even for attack types the model has seen. At the same thresholds, the
Mahalanobis alarm flags 3.9% of attack rows in the held-out validation slice but 11.4% of the 9,083
seen-type attack rows in `KDDTest+` (2.9× as many); individual seen types such as `pod` (73%) and
`warezmaster` (54%) are flagged often. Unseen-type rows are flagged more (45.4%), so there is
some signal beyond shift, but part of the headline AUROC comes from separating attacks from normal traffic, which is easier
(normal rows are flagged 2.3%). Against seen-type attacks only, AUROC falls from 0.878 to 0.820 for
Mahalanobis, from 0.820 to 0.700 for Isolation Forest and from 0.808 to 0.783 for max-softmax.
Read the alarms as "unlike the training data", not strictly "a new attack type". A cleaner test would hold attack types out of
training inside `KDDTrain+`; that is not done here.

| Alarm | Validation: normal | Validation: attacks | KDDTest+: normal (9,711) | KDDTest+: seen-type attacks (9,083) | KDDTest+: unseen-type (3,750) |
|---|---|---|---|---|---|
| Isolation Forest | 1.8% | 8.7% | 0.6% | 8.5% | 39.4% |
| Mahalanobis | 5.9% | 3.9% | 2.3% | 11.4% | 45.4% |
| Max-softmax (ANN) | 5.3% | 4.7% | 6.8% | 14.0% | 36.5% |
| Mahalanobis OR max-softmax | 10.1% | 7.7% | 8.2% | 20.4% | 57.7% |

### Calibration and abstention

- **Calibration does not fix the shift.** The fitted temperature is 1.10 and ECE only moves from 0.225 to 0.222. Mean
  confidence is 0.982 on seen-type rows and 0.932 on unseen-type rows, while test accuracy is 0.751 (± 0.022).
  The validation slice is in-distribution, so temperature scaling cannot correct the shift to `KDDTest+`.
- **AUROC direction within R2L.** Comparing unseen-type R2L rows with seen-type R2L rows, the confidence-based AUROC is 0.28
  (seeds: 0.27, 0.38, 0.19). This is *below* 0.5: the MLP is **more** confident on unseen-type R2L rows than on seen-type
  R2L rows.
- **Abstention helps modestly.** Abstaining below 0.99 confidence keeps 83.2% of rows at accuracy 0.827 (vs 0.751 with no abstention),
  abstaining on 41.4% of unseen-type rows and 11.9% of seen-type rows.
- **"TPR at 5% FPR" is fragile.** The Mahalanobis ROC is nearly flat up to about 4% false alarms and then rises steeply, because large unseen types
  (`apache2`, `processtable`, `mscan`) score in a narrow band. In one fit the TPR is 3.5% at 4% FPR, 14.9% at 5% and 45.7% at 6.7%
  (`results/openset/threshold_sensitivity.txt`), so a single "TPR at 5% FPR" figure can swing widely with small changes. Prefer AUROC or the full operating
  point. The `oracle_tpr5_*` columns of `openset_runs.csv` choose the threshold using test labels, so they are upper bounds and are for reference only.

To use the detector on new rows: `OpenSetDetector(seed).fit(X_train, y_train).predict(X)` returns the predicted class, confidence and an `unknown` flag per row.

*Generated from `results/openset/` (Python 3.13.10, scikit-learn 1.9.1, pandas 3.1.2; run recorded 2026-12-06T14:13:40+00:00; git commit
`fa149fcf71` with uncommitted changes).*

<!-- OPENSET:END -->

## Reproducibility

- **Check the numbers:** `python src/verify_readme.py` compares every table and quoted figure in this README with the files under `results/` and fails if any differ. After re-running the open-set experiment, run `python src/render_openset_readme.py` first.
- **Environments:** the six main-grid files (`results/metrics_*.csv`) were produced in a Linux sandbox with Python 3.12.3, scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.4. The open-set files record their own environment and git commit in `results/openset/run_info.json`.
- **Dependencies:** `requirements.txt` gives minimum versions; `requirements-lock.txt` pins exact versions (replace it with `pip freeze` from your own virtual environment (in PowerShell: `pip freeze | Out-File -Encoding utf8 requirements-lock.txt`) after a successful run).
- **Pinned version:** results as reported here correspond to the git tag `v1.0` (`git checkout v1.0`).
- **Data:** the NSL-KDD files are not stored in the repo; see Setup for the download commands.

## Limitations

- SVM is a single run; ANN has 3 seeds and shows up to ±0.03 swings in test accuracy between seeds.
- In the main tables the MLP is capped at 60 epochs and does not fully converge (scikit-learn warns about this); the open-set section uses an early-stopped MLP. Hyperparameters, including k=30 features, were fixed up front and not tuned.
- U2R has 67 test rows, so its recall moves in steps of about 1.5 points.
- Random oversampling copies rows rather than creating new ones, so heavy duplication (U2R ×192) invites memorization. SMOTE or similar is a natural next step.
- The open-set results use 3 seeds and one 80/20 split per seed, so thresholds are noisy estimates. "Unseen" is confounded with test-file shift (see Caveat 2 in that section).
- Only the Python side was exercised in the experiments. The rewritten GUI has been syntax-checked but not run on a display.
- Timings in the logs were measured with several jobs sharing one core, so they are not clean benchmarks.