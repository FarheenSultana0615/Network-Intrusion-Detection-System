import datetime, json, os, platform, subprocess, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy, sklearn
from sklearn.metrics import roc_auc_score, f1_score

from pipeline import load_nsl_kdd, load_raw_attacks, ATTACK_CATEGORY, CLASSES
from openset import OpenSetDetector, ece, tpr_at_fpr, unseen_mask

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
D, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "results", "openset")
os.makedirs(OUT, exist_ok=True)
SNMP = ["snmpguess", "snmpgetattack"]
COMB = "combined (mahalanobis OR max-softmax)"

Xtr, ytr = load_nsl_kdd(os.path.join(D, "KDDTrain+.txt"))
Xte, yte = load_nsl_kdd(os.path.join(D, "KDDTest+.txt"))
raw_tr = load_raw_attacks(os.path.join(D, "KDDTrain+.txt"))
raw_te = load_raw_attacks(os.path.join(D, "KDDTest+.txt"))
unseen = unseen_mask(raw_tr, raw_te)
y_te = yte.to_numpy()
r2l = y_te == "R2L"
unseen_r2l = unseen & r2l
snmp = raw_te.isin(SNMP).to_numpy()
unseen_r2l_other = unseen_r2l & ~snmp          # unseen R2L without the two SNMP types
normal_te = y_te == "normal"
seen_attack = ~unseen & ~normal_te             # attack rows whose exact type IS in training
print(f"unseen-type rows {unseen.sum()} (R2L {unseen_r2l.sum()}, of which SNMP {(unseen_r2l & snmp).sum()}); "
      f"seen rows {(~unseen).sum()} (normal {normal_te.sum()}, seen-type attacks {seen_attack.sum()})", flush=True)

seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
rows, calib, curves, types = [], [], [], []
for seed in seeds:
    det = OpenSetDetector(seed).fit(Xtr, ytr)
    r = det.evaluate(Xte)
    correct = r["pred"] == y_te
    conf, S, T = r["conf"], r["scores"], det.thresholds
    flags = {k: S[k] > T[k] for k in S}
    flags[COMB] = flags["mahalanobis"] | flags["max-softmax"]
    vflags = {k: det.val_scores[k] > T[k] for k in S}
    vflags[COMB] = vflags["mahalanobis"] | vflags["max-softmax"]
    v_norm = det.val_labels == "normal"

    for name, flag in flags.items():
        row = dict(seed=seed, method=name,
                   flag_rate_seen=flag[~unseen].mean(), flag_rate_normal=flag[normal_te].mean(),
                   flag_rate_seen_attack=flag[seen_attack].mean(), flag_rate_unseen=flag[unseen].mean(),
                   flag_rate_unseen_r2l=flag[unseen_r2l].mean(),
                   flag_rate_unseen_r2l_snmp=flag[unseen_r2l & snmp].mean(),
                   flag_rate_unseen_r2l_other=flag[unseen_r2l_other].mean(),
                   val_flag_normal=vflags[name][v_norm].mean(), val_flag_attack=vflags[name][~v_norm].mean(),
                   acc_unflagged=correct[~flag].mean(), coverage=(~flag).mean())
        if name in S:
            for tag, tgt, base in [("all", unseen, ~unseen), ("r2l", unseen_r2l, ~unseen),
                                   ("vs_seen_attacks", unseen, seen_attack)]:
                keep = base | tgt
                yy = tgt[keep].astype(int)
                row[f"auroc_{tag}"] = roc_auc_score(yy, S[name][keep])
            keep = (~unseen) | unseen
            row["oracle_tpr5_all"] = tpr_at_fpr(unseen.astype(int), S[name])
            keep = (~unseen) | unseen_r2l
            row["oracle_tpr5_r2l"] = tpr_at_fpr(unseen_r2l[keep].astype(int), S[name][keep])
        rows.append(row)

    calib.append(dict(seed=seed, epochs=det.epochs, hit_epoch_cap=det.hit_epoch_cap, temperature=det.temperature,
                      test_acc=correct.mean(), macro_f1=f1_score(y_te, r["pred"], average="macro"),
                      ece_raw=ece(r["raw_conf"], correct.astype(float)), ece_cal=ece(conf, correct.astype(float)),
                      conf_seen=conf[~unseen].mean(), conf_unseen=conf[unseen].mean(),
                      auroc_within_r2l=roc_auc_score(unseen[r2l], 1 - conf[r2l])))
    for thr in [0.0, 0.5, 0.7, 0.9, 0.95, 0.99]:
        k = conf >= thr
        curves.append(dict(seed=seed, threshold=thr, coverage=k.mean(), accuracy_kept=correct[k].mean(),
                           abstain_seen=1 - k[~unseen].mean(), abstain_unseen=1 - k[unseen].mean()))
    g = pd.DataFrame({"attack": raw_te.to_numpy(), **flags, "pred_normal": r["pred"] == "normal",
                      "mean_conf": conf}).groupby("attack")
    t = g.mean(); t["n"] = g.size(); t["seed"] = seed
    types.append(t.reset_index())
    last_scores = S["mahalanobis"]
    print(f"seed {seed} done: epochs={det.epochs} (cap hit: {det.hit_epoch_cap}) T={det.temperature:.2f} "
          f"acc={correct.mean():.3f}", flush=True)

runs = pd.DataFrame(rows); runs.to_csv(f"{OUT}/openset_runs.csv", index=False)
runs.drop(columns="seed").groupby("method").agg(["mean", "std"]).round(4).to_csv(f"{OUT}/openset_summary.csv")
cal = pd.DataFrame(calib); cal.to_csv(f"{OUT}/calibration_runs.csv", index=False)
cal.drop(columns=["seed", "hit_epoch_cap"]).agg(["mean", "std"]).T.round(4).to_csv(f"{OUT}/calibration_summary.csv")
pd.DataFrame(curves).drop(columns="seed").groupby("threshold").mean().reset_index().round(4).to_csv(
    f"{OUT}/abstention_curve.csv", index=False)
pt = pd.concat(types).groupby("attack").mean(numeric_only=True).drop(columns="seed")
pt["category"] = [ATTACK_CATEGORY[a] for a in pt.index]
pt["unseen_in_train"] = [a in set(raw_te[unseen]) for a in pt.index]
pt = pt.sort_values(["unseen_in_train", "mahalanobis"], ascending=False).round(4)
pt.to_csv(f"{OUT}/per_attack_type_flag_rates.csv")

def git_info():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=10)
        if h.returncode:
            return None
        d = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT, timeout=10)
        return {"commit": h.stdout.strip(), "uncommitted_changes": bool(d.stdout.strip())}
    except Exception:
        return None
json.dump({"seeds": seeds, "python": platform.python_version(), "platform": platform.platform(),
           "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
           "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "git": git_info(),
           "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")},
          open(f"{OUT}/run_info.json", "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].hist(np.log10(last_scores[~unseen] + 1e-3), bins=60, alpha=.6, density=True, label="seen-type rows")
ax[0].hist(np.log10(last_scores[unseen] + 1e-3), bins=60, alpha=.6, density=True, label="unseen-type rows")
ax[0].set_xlabel("log10 Mahalanobis score (last seed)"); ax[0].set_ylabel("density"); ax[0].legend()
u = pt[pt.unseen_in_train].sort_values("mahalanobis")
ax[1].barh([f"{a} ({int(n)})" for a, n in zip(u.index, u.n)], u["mahalanobis"])
ax[1].set_xlabel("share flagged 'unknown' (threshold from validation)"); ax[1].set_title("Unseen attack types")
fig.tight_layout(); fig.savefig(f"{OUT}/openset_overview.png", dpi=150)
print("DONE", flush=True)