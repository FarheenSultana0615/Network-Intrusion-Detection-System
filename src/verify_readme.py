"""Check that README numbers match files under results/.   python src/verify_readme.py

1. Every generated block (OPENSET, MAIN table, SMOTE sentence, HELDOUT, UNSW) must equal a fresh render of results/.
2. Every row of the main results table (SVM/ANN x none, class_weight, oversample, smote) must equal the means recomputed
   from results/metrics_all_runs.csv.
3. Headline ranges, the SMOTE sentence and the R2L novelty count in the README prose must match the same data.
Exit code 1 if anything differs.
"""
import os, sys
import pandas as pd
from render_readme import ROOT, BLOCKS, main_table_rows

readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
bad = []
for name, b in BLOCKS.items():
    a, e, fn = b["start"], b["end"], b["fn"]
    if a not in readme or e not in readme:
        bad.append(f"{name}: markers missing in README"); continue
    if readme[readme.index(a) + len(a):readme.index(e)].strip() != fn().strip():
        bad.append(f"{name} block differs from a fresh render: run python src/render_readme.py")

_, mean, _ = main_table_rows()
claims = [f"{round(mean.train_acc.min() * 100)}–{mean.train_acc.max() * 100:.1f}% (train) against {round(mean.test_acc.min() * 100)}–{round(mean.test_acc.max() * 100)}% (test)",
          f"{mean.macro_f1.min():.2f}–{mean.macro_f1.max():.2f} macro-F1"]
pt = pd.read_csv(os.path.join(ROOT, "results", "openset", "per_attack_type_flag_rates.csv"), index_col=0)
r2l = pt[pt.category == "R2L"]
n_un, n_all = int(r2l[r2l.unseen_in_train].n.sum()), int(r2l.n.sum())
claims.append(f"{n_un} of the {n_all:,} R2L test rows ({round(100 * n_un / n_all)}%)")
for c in claims:
    if c not in readme:
        bad.append(f"README prose claim not matching results: expected text '{c}'")

if bad:
    print("MISMATCHES:"); [print(" -", b) for b in bad]; sys.exit(1)
print(f"OK: {len(BLOCKS)} generated blocks and {len(claims)} prose claims all match results/.")