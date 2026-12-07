"""UNSW-NB15 replication (second dataset): imbalance strategies on the official split, and leave-one-category-out novelty.

Needs the two official CSVs in one folder (not stored in this repo; see README):
    UNSW_NB15_training-set.csv   UNSW_NB15_testing-set.csv
Usage:  python src/run_unsw.py --data data/unsw --mode both --seeds 0 1
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline import train_model, predict
from openset import OpenSetDetector
from unsw import load_unsw, make_preprocessor, CLASS_ORDER, CATEGORICAL
from provenance import write_run_info

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
COMB = "combined (mahalanobis OR max-softmax)"
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "unsw"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "unsw"))
ap.add_argument("--mode", choices=["grid", "heldout", "both"], default="both")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--strategies", default="none,class_weight,oversample,smote")
ap.add_argument("--types", default="Worms,Shellcode,Backdoor,Analysis,Reconnaissance,Fuzzers",
                help="attack categories held out one at a time")
ap.add_argument("--target", type=int, default=10000, help="rows per minority class for oversample/smote")
ap.add_argument("--k", type=int, default=40, help="features kept by chi-squared selection")
ap.add_argument("--max-rows", type=int, default=None, help="subsample train and test (for quick checks only)")
args = ap.parse_args()

tr_path = os.path.join(args.data, "UNSW_NB15_training-set.csv")
te_path = os.path.join(args.data, "UNSW_NB15_testing-set.csv")
for p in (tr_path, te_path):
    if not os.path.exists(p):
        sys.exit(f"Missing {p}\nDownload the two CSVs from https://research.unsw.edu.au/projects/unsw-nb15-dataset "
                 "(CSV Files > Training and Testing Sets) and put them in that folder without renaming them.")
os.makedirs(args.out, exist_ok=True)
Xtr, ytr = load_unsw(tr_path)
Xte, yte = load_unsw(te_path)
if args.max_rows:
    a = Xtr.sample(min(args.max_rows, len(Xtr)), random_state=0).index
    b = Xte.sample(min(args.max_rows, len(Xte)), random_state=0).index
    Xtr, ytr, Xte, yte = Xtr.loc[a], ytr.loc[a], Xte.loc[b], yte.loc[b]
Xtr, ytr, Xte, yte = Xtr.reset_index(drop=True), ytr.reset_index(drop=True), Xte.reset_index(drop=True), yte.reset_index(drop=True)
numeric = [c for c in Xtr.columns if c not in CATEGORICAL]
factory = make_preprocessor(numeric, k=args.k)
classes = [c for c in CLASS_ORDER if c in set(ytr)]
assert set(yte) <= set(classes), f"test has categories absent from train: {set(yte) - set(classes)}"
print(pd.concat([ytr.value_counts(), yte.value_counts()], axis=1, keys=["train", "test"]).reindex(classes).to_string(), flush=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

if args.mode in ("grid", "both"):
    rows = []
    for seed in args.seeds:
        for strat in args.strategies.split(","):
            pre, model = train_model("ANN", strat, Xtr, ytr, seed=seed, oversample_target=args.target,
                                     converged=True, preprocessor=factory)
            ptr, pte = predict(pre, model, Xtr), predict(pre, model, Xte)
            p, r, f, _ = precision_recall_fscore_support(yte, pte, labels=classes, zero_division=0)
            row = dict(seed=seed, strategy=strat, epochs=int(model.n_iter_), train_acc=accuracy_score(ytr, ptr),
                       test_acc=accuracy_score(yte, pte), macro_f1=f1_score(yte, pte, labels=classes, average="macro", zero_division=0))
            for i, c in enumerate(classes):
                row.update({f"P_{c}": p[i], f"R_{c}": r[i], f"F1_{c}": f[i]})
            rows.append(row)
            print(f"seed {seed} {strat:12s} epochs={row['epochs']} test_acc={row['test_acc']:.3f} macroF1={row['macro_f1']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(f"{args.out}/unsw_grid_runs.csv", index=False)
    g = pd.DataFrame(rows)
    summ = g.drop(columns="seed").groupby("strategy").agg(["mean", "std"]).round(4)
    summ.to_csv(f"{args.out}/unsw_grid_summary.csv")
    print(g.drop(columns="seed").groupby("strategy").mean().round(3).T.to_string())

if args.mode in ("heldout", "both"):
    raw = ytr.to_numpy()
    rows, misc = [], []
    for seed in args.seeds:
        for held in args.types.split(","):
            is_h = raw == held
            assert is_h.sum() > 0, f"{held} not in the training file"
            X_rest, y_rest = Xtr[~is_h], ytr[~is_h]
            dev, ev = train_test_split(np.arange(len(y_rest)), test_size=0.15, stratify=y_rest, random_state=seed)
            det = OpenSetDetector(seed, classes=CLASS_ORDER, preprocessor=factory).fit(X_rest.iloc[dev], y_rest.iloc[dev])
            X_eval = pd.concat([X_rest.iloc[ev], Xtr[is_h]])
            y_eval = pd.concat([y_rest.iloc[ev], ytr[is_h]]).to_numpy()
            is_un = np.r_[np.zeros(len(ev), bool), np.ones(int(is_h.sum()), bool)]
            seen_att = ~is_un & (y_eval != "Normal")
            r = det.evaluate(X_eval)
            S, T = r["scores"], det.thresholds
            flags = {k: S[k] > T[k] for k in S}
            flags[COMB] = flags["mahalanobis"] | flags["max-softmax"]
            for name, flag in flags.items():
                row = dict(seed=seed, held_out=held, n_unseen=int(is_un.sum()), n_seen_eval=int((~is_un).sum()), method=name,
                           flag_rate_seen=flag[~is_un].mean(), flag_rate_seen_attack=flag[seen_att].mean(),
                           flag_rate_unseen=flag[is_un].mean())
                if name in S:
                    row["auroc_all"] = roc_auc_score(is_un, S[name])
                    keep = seen_att | is_un
                    row["auroc_vs_seen_attacks"] = roc_auc_score(is_un[keep], S[name][keep])
                rows.append(row)
            misc.append(dict(seed=seed, held_out=held, n_unseen=int(is_un.sum()), pred_normal=(r["pred"][is_un] == "Normal").mean(),
                             mean_conf_unseen=r["conf"][is_un].mean(), mean_conf_seen=r["conf"][~is_un].mean(), epochs=det.epochs))
            print(f"seed {seed} held out {held:16s} n={int(is_un.sum()):6d} Mahalanobis AUROC "
                  f"{[x for x in rows if x['method'] == 'mahalanobis'][-1]['auroc_all']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(f"{args.out}/unsw_heldout_runs.csv", index=False)
    runs = pd.DataFrame(rows)
    pd.DataFrame(misc).to_csv(f"{args.out}/unsw_heldout_predictions.csv", index=False)
    runs.groupby(["held_out", "method"]).mean(numeric_only=True).drop(columns="seed").round(4).to_csv(f"{args.out}/unsw_heldout_by_type.csv")
    over = runs.groupby(["seed", "method"]).mean(numeric_only=True).groupby("method").agg(["mean", "std"]).round(4)
    over.to_csv(f"{args.out}/unsw_heldout_overall.csv")
    print(over.T.to_string())
write_run_info(args.out, seeds=args.seeds, mode=args.mode, strategies=args.strategies, held_out=args.types, max_rows=args.max_rows)
print("DONE", flush=True)
