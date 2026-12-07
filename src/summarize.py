"""Aggregate results/metrics_*.csv into results/summary.md and results/recall_by_class.png."""
import glob, os
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), "..", "results")
CL = ["normal", "DoS", "Probe", "R2L", "U2R"]; ST = ["none", "class_weight", "oversample", "smote"]
m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/metrics_SVM_*.csv") + glob.glob(f"{R}/metrics_ANN_*.csv"))])
m.to_csv(f"{R}/metrics_all_runs.csv", index=False)
g = m.groupby(["model", "strategy"]).mean(numeric_only=True).drop(columns="seed").reindex(
    pd.MultiIndex.from_product([["SVM", "ANN"], ST]))
sd = m.groupby(["model", "strategy"])[["macro_f1", "test_acc"]].std()
out = ["# Summary (means over seeds; ANN = 3 seeds, SVM = 1 deterministic run)\n",
       "| Model | Strategy | Train acc | Test acc | Train macro-F1 | Test macro-F1 |", "|---|---|---|---|---|---|"]
for (a, b), r in g.iterrows():
    s = sd.loc[(a, b), "macro_f1"] if (a, b) in sd.index and pd.notna(sd.loc[(a, b), "macro_f1"]) else None
    out.append(f"| {a} | {b} | {r.train_acc:.3f} | {r.test_acc:.3f} | {r.train_macro_f1:.3f} | "
               f"{r.macro_f1:.3f}{'' if s is None else f' (sd {s:.3f})'} |")
for k, name in [("P", "Precision"), ("R", "Recall"), ("F1", "F1")]:
    out += ["", f"## {name} per class (test)", "| Model | Strategy | " + " | ".join(CL) + " |",
            "|---|---|" + "---|" * len(CL)]
    for (a, b), r in g.iterrows():
        out.append(f"| {a} | {b} | " + " | ".join(f"{r[f'{k}_{c}']:.3f}" for c in CL) + " |")
open(f"{R}/summary.md", "w").write("\n".join(out) + "\n")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for i, mod in enumerate(["SVM", "ANN"]):
    for j, st in enumerate(ST):
        ax[i].bar([x + (j - 1.5) * 0.2 for x in range(5)], [g.loc[(mod, st), f"R_{c}"] for c in CL], 0.2, label=st)
    ax[i].set_xticks(range(5)); ax[i].set_xticklabels(CL); ax[i].set_title(mod); ax[i].set_ylim(0, 1)
ax[0].set_ylabel("Recall on KDDTest+"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{R}/recall_by_class.png", dpi=160)
print("\n".join(out[:10]))