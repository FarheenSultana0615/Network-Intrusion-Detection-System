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

ANN rows are means over 3 seeds; the SVM is deterministic (1 run).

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

## Limitations

- SVM is a single run; ANN has 3 seeds and shows up to ±0.03 swings in test accuracy between seeds.
- The MLP is capped at 60 epochs and does not fully converge (scikit-learn warns about this). Hyperparameters, including k=30 features, were fixed up front and not tuned.
- U2R has 67 test rows, so its recall moves in steps of about 1.5 points.
- Random oversampling copies rows rather than creating new ones, so heavy duplication (U2R ×192) invites memorization. SMOTE or similar is a natural next step.
- Only the Python side was exercised in the experiments. The rewritten GUI has been syntax-checked but not run on a display.
- Timings in the logs were measured with several jobs sharing one core, so they are not clean benchmarks.
