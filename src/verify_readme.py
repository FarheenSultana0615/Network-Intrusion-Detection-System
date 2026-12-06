import os, sys
import pandas as pd
from render_openset_readme import ROOT, START, END, render, f3

readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
bad = []

block = readme[readme.index(START) + len(START):readme.index(END)].strip("\n")
if block.strip() != render().strip():
    bad.append("open-set section differs from a fresh render: run python src/render_openset_readme.py")

m = pd.read_csv(os.path.join(ROOT, "results", "metrics_all_runs.csv"))
mean = m.groupby(["model", "strategy"]).mean(numeric_only=True)
sd = m.groupby(["model", "strategy"]).std(numeric_only=True)
for model in ["SVM", "ANN"]:
    for strat in ["none", "class_weight", "oversample"]:
        r = mean.loc[(model, strat)]
        f1 = f3(r.macro_f1) if model == "SVM" else f"{f3(r.macro_f1)} ± {f3(sd.loc[(model, strat), 'macro_f1'])}"
        cells = [model, strat, f3(r.train_acc), f3(r.test_acc), f1, f3(r.R_R2L), f3(r.R_U2R), f3(r.P_U2R)]
        row = "| " + " | ".join(cells) + " |"
        if row not in readme:
            bad.append(f"main table row not found or different: {row}")

lo_tr, hi_tr, lo_te, hi_te = mean.train_acc.min(), mean.train_acc.max(), mean.test_acc.min(), mean.test_acc.max()
claims = [f"{round(lo_tr * 100)}–{hi_tr * 100:.1f}% (train) against {round(lo_te * 100)}–{round(hi_te * 100)}% (test)",
          f"{mean.macro_f1.min():.2f}–{mean.macro_f1.max():.2f} macro-F1"]
pt = pd.read_csv(os.path.join(ROOT, "results", "openset", "per_attack_type_flag_rates.csv"), index_col=0)
r2l = pt[pt.category == "R2L"]
n_un = int(r2l[r2l.unseen_in_train].n.sum()); n_all = int(r2l.n.sum())
claims.append(f"{n_un} of the {n_all:,} R2L test rows ({round(100 * n_un / n_all)}%)")
for c in claims:
    if c not in readme:
        bad.append(f"README prose claim not matching results: expected text '{c}'")

if bad:
    print("MISMATCHES:"); [print(" -", b) for b in bad]; sys.exit(1)
print(f"OK: open-set section, 6 main-table rows and {len(claims)} prose claims all match results/.")