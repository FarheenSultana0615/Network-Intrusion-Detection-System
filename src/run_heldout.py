"""Leave-one-attack-type-out inside KDDTrain+ (no KDDTest+ shift).

For each held-out attack type: remove ALL its rows from training, fit the open-set detector on the rest, then ask
whether the held-out rows are flagged more than fresh rows of types the model did train on. Seen and held-out rows come
from the same file and distribution, so this separates "new attack type" from "test-file shift".

Usage: python src/run_heldout.py [--types smurf,satan,...] [--seeds 0 1] [--out results/heldout]
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline import load_nsl_kdd, load_raw_attacks, ATTACK_CATEGORY
from openset import OpenSetDetector
from provenance import write_run_info

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TYPES = "smurf,neptune,satan,ipsweep,back,warezclient,guess_passwd,buffer_overflow"
COMB = "combined (mahalanobis OR max-softmax)"
ap = argparse.ArgumentParser()
ap.add_argument("--types", default=DEFAULT_TYPES)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "heldout"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

D = os.path.join(HERE, "..", "data")
Xtr, ytr = load_nsl_kdd(os.path.join(D, "KDDTrain+.txt"))
raw = load_raw_attacks(os.path.join(D, "KDDTrain+.txt")).to_numpy()
rows, misc = [], []
for seed in args.seeds:
    for held in args.types.split(","):
        is_h = raw == held
        assert is_h.sum() > 0, f"{held} not in KDDTrain+"
        cat = ATTACK_CATEGORY[held]
        X_rest, y_rest = Xtr[~is_h], ytr[~is_h]
        dev, ev = train_test_split(np.arange(len(y_rest)), test_size=0.15, stratify=y_rest, random_state=seed)
        det = OpenSetDetector(seed).fit(X_rest.iloc[dev], y_rest.iloc[dev])      # inner 80/20 = fit/validation
        X_eval = pd.concat([X_rest.iloc[ev], Xtr[is_h]])
        y_eval = pd.concat([y_rest.iloc[ev], ytr[is_h]]).to_numpy()
        is_un = np.r_[np.zeros(len(ev), bool), np.ones(int(is_h.sum()), bool)]
        seen_att = ~is_un & (y_eval != "normal")
        r = det.evaluate(X_eval)
        S, T = r["scores"], det.thresholds
        flags = {k: S[k] > T[k] for k in S}
        flags[COMB] = flags["mahalanobis"] | flags["max-softmax"]
        for name, flag in flags.items():
            row = dict(seed=seed, held_out=held, category=cat, n_unseen=int(is_un.sum()), n_seen_eval=int((~is_un).sum()),
                       method=name, flag_rate_seen=flag[~is_un].mean(), flag_rate_seen_attack=flag[seen_att].mean(),
                       flag_rate_unseen=flag[is_un].mean())
            if name in S:
                row["auroc_all"] = roc_auc_score(is_un, S[name])
                keep = seen_att | is_un
                row["auroc_vs_seen_attacks"] = roc_auc_score(is_un[keep], S[name][keep])
            rows.append(row)
        misc.append(dict(seed=seed, held_out=held, category=cat, n_unseen=int(is_un.sum()),
                         pred_normal=(r["pred"][is_un] == "normal").mean(),
                         pred_correct_category=(r["pred"][is_un] == cat).mean(),
                         mean_conf_unseen=r["conf"][is_un].mean(), mean_conf_seen=r["conf"][~is_un].mean(),
                         epochs=det.epochs))
        print(f"seed {seed} held out {held:16s} n={int(is_un.sum()):6d}  Mahalanobis AUROC "
              f"{[x for x in rows if x['method']=='mahalanobis'][-1]['auroc_all']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(f"{args.out}/heldout_runs.csv", index=False)

runs, misc = pd.DataFrame(rows), pd.DataFrame(misc)
runs.to_csv(f"{args.out}/heldout_runs.csv", index=False)
misc.to_csv(f"{args.out}/heldout_predictions.csv", index=False)
by_type = runs.groupby(["held_out", "category", "method"]).mean(numeric_only=True).drop(columns="seed").round(4)
by_type.to_csv(f"{args.out}/heldout_by_type.csv")
overall = runs.groupby(["seed", "method"]).mean(numeric_only=True)       # equal weight per held-out type
overall = overall.groupby("method").agg(["mean", "std"]).round(4)
overall.to_csv(f"{args.out}/heldout_overall.csv")
write_run_info(args.out, seeds=args.seeds, held_out_types=args.types.split(","))
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(overall.T.to_string())
fig, ax = plt.subplots(figsize=(9, 4))
w = runs[runs.method.isin(["mahalanobis", "isolation forest", "max-softmax"])].groupby(["held_out", "method"]).auroc_all.mean().unstack()
w.plot.bar(ax=ax); ax.set_ylabel("AUROC: held-out type vs fresh seen rows"); ax.axhline(0.5, color="k", lw=.6)
fig.tight_layout(); fig.savefig(f"{args.out}/heldout_auroc.png", dpi=150)
print("DONE", flush=True)
