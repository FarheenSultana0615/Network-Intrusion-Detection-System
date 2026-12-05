"""Run the open-set experiments:  python src/run_openset.py 0 1 2   (seeds)"""
import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score

from pipeline import load_nsl_kdd, load_raw_attacks, ATTACK_CATEGORY, CLASSES
from openset import OpenSetDetector, ece, tpr_at_fpr, unseen_mask

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
D, OUT = os.path.join(HERE, "..", "data"), os.path.join(HERE, "..", "results", "openset")
os.makedirs(OUT, exist_ok=True)

Xtr, ytr = load_nsl_kdd(os.path.join(D, "KDDTrain+.txt"))
Xte, yte = load_nsl_kdd(os.path.join(D, "KDDTest+.txt"))
raw_tr, raw_te = load_raw_attacks(os.path.join(D, "KDDTrain+.txt")), load_raw_attacks(os.path.join(D, "KDDTest+.txt"))
unseen = unseen_mask(raw_tr, raw_te)
r2l = (yte == "R2L").to_numpy()
unseen_r2l = unseen & r2l
y_te = yte.to_numpy()
print(f"unseen-type rows {unseen.sum()} (R2L {unseen_r2l.sum()}); seen rows {(~unseen).sum()}", flush=True)

seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
rows, calib, curves, types = [], [], [], []
for seed in seeds:
    det = OpenSetDetector(seed).fit(Xtr, ytr)
    r = det.evaluate(Xte)
    correct = r["pred"] == y_te
    conf, S, T = r["conf"], r["scores"], det.thresholds
    flags = {k: S[k] > T[k] for k in S}
    flags["combined (mahalanobis OR max-softmax)"] = flags["mahalanobis"] | flags["max-softmax"]

    for name, flag in flags.items():
        row = dict(seed=seed, method=name,
                   flag_rate_seen=flag[~unseen].mean(),          # realised false-alarm rate on test
                   flag_rate_unseen=flag[unseen].mean(),
                   flag_rate_unseen_r2l=flag[unseen_r2l].mean(),
                   acc_unflagged=correct[~flag].mean(), coverage=(~flag).mean())
        if name in S:
            for tag, tgt in [("all", unseen), ("r2l", unseen_r2l)]:
                keep = (~unseen) | tgt
                yy = tgt[keep].astype(int)
                row[f"auroc_{tag}"] = roc_auc_score(yy, S[name][keep])
                row[f"oracle_tpr5_{tag}"] = tpr_at_fpr(yy, S[name][keep])
        rows.append(row)

    within = roc_auc_score(unseen[r2l], 1 - conf[r2l])        # unseen-type R2L vs seen-type R2L
    calib.append(dict(seed=seed, temperature=det.temperature, test_acc=correct.mean(),
                      macro_f1=f1_score(y_te, r["pred"], average="macro"),
                      ece_raw=ece(r["raw_conf"], correct.astype(float)), ece_cal=ece(conf, correct.astype(float)),
                      conf_seen=conf[~unseen].mean(), conf_unseen=conf[unseen].mean(),
                      auroc_within_r2l=within))
    for thr in [0.0, 0.5, 0.7, 0.9, 0.95, 0.99]:
        k = conf >= thr
        curves.append(dict(seed=seed, threshold=thr, coverage=k.mean(), accuracy_kept=correct[k].mean(),
                           abstain_seen=1 - k[~unseen].mean(), abstain_unseen=1 - k[unseen].mean()))
    g = pd.DataFrame({"attack": raw_te.to_numpy(), **{k: v for k, v in flags.items()}}).groupby("attack")
    t = g.mean(); t["n"] = g.size(); t["seed"] = seed
    types.append(t.reset_index())
    last_scores = S["mahalanobis"]
    print(f"seed {seed} done: T={det.temperature:.2f} acc={correct.mean():.3f}", flush=True)

runs = pd.DataFrame(rows)
runs.to_csv(f"{OUT}/openset_runs.csv", index=False)
summ = runs.drop(columns="seed").groupby("method").agg(["mean", "std"]).round(3)
summ.to_csv(f"{OUT}/openset_summary.csv")
cal = pd.DataFrame(calib); cal.to_csv(f"{OUT}/calibration_runs.csv", index=False)
cal_s = cal.drop(columns="seed").agg(["mean", "std"]).T.round(4); cal_s.to_csv(f"{OUT}/calibration_summary.csv")
curve = pd.DataFrame(curves).drop(columns="seed").groupby("threshold").mean().reset_index().round(3)
curve.to_csv(f"{OUT}/abstention_curve.csv", index=False)
pt = pd.concat(types).groupby("attack").mean(numeric_only=True).drop(columns="seed")
pt["category"] = [ATTACK_CATEGORY[a] for a in pt.index]
pt["unseen_in_train"] = [a in set(raw_te[unseen]) for a in pt.index]
pt = pt.sort_values(["unseen_in_train", "mahalanobis"], ascending=False).round(3)
pt.to_csv(f"{OUT}/per_attack_type_flag_rates.csv")

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\n== novelty / alarms (mean, sd over seeds) =="); print(summ.T.to_string())
print("\n== calibration =="); print(cal_s.to_string())
print("\n== abstention =="); print(curve.to_string(index=False))
print("\n== per attack type, share flagged (Mahalanobis threshold from validation) ==")
print(pt[["n", "category", "unseen_in_train", "mahalanobis", "isolation forest", "max-softmax"]].to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].hist(np.log10(last_scores[~unseen] + 1e-3), bins=60, alpha=.6, density=True, label="seen-type rows")
ax[0].hist(np.log10(last_scores[unseen] + 1e-3), bins=60, alpha=.6, density=True, label="unseen-type rows")
ax[0].set_xlabel("log10 Mahalanobis score (last seed)"); ax[0].set_ylabel("density"); ax[0].legend()
u = pt[pt.unseen_in_train].sort_values("mahalanobis")
ax[1].barh([f"{a} ({int(n)})" for a, n in zip(u.index, u.n)], u["mahalanobis"])
ax[1].set_xlabel("share flagged 'unknown' (threshold from validation)"); ax[1].set_title("Unseen attack types")
fig.tight_layout(); fig.savefig(f"{OUT}/openset_overview.png", dpi=150)
print("DONE", flush=True)
