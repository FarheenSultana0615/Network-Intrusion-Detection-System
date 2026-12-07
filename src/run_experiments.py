"""Run SVM/ANN x {none, class_weight, oversample} on official train/test; write results/."""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score, confusion_matrix
from provenance import write_run_info
from pipeline import load_nsl_kdd, fit_predict, CLASSES, ATTACK_CATEGORY

warnings.filterwarnings("ignore")
D = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
Xtr, ytr = load_nsl_kdd(os.path.join(D, "KDDTrain+.txt"))
Xte, yte = load_nsl_kdd(os.path.join(D, "KDDTest+.txt"))
raw_te = pd.read_csv(os.path.join(D, "KDDTest+.txt"), header=None).iloc[:, 41]
raw_tr = pd.read_csv(os.path.join(D, "KDDTrain+.txt"), header=None).iloc[:, 41]
novel = ~raw_te.isin(set(raw_tr))           # test rows whose exact attack type is absent from train

SEEDS = {"SVM": [0], "ANN": [0, 1, 2]}      # SVC is deterministic; MLP varies with seed
rows, cms, novel_rows = [], {}, []
JOB = sys.argv[1:3]                          # e.g. SVM class_weight
TAG = "_".join(JOB)
for model in ["SVM", "ANN"]:
    for strat in ["none", "class_weight", "oversample", "smote"]:
        if JOB and [model, strat] != JOB:
            continue
        for seed in SEEDS[model]:
            t = time.time()
            ptr, pte = fit_predict(model, strat, Xtr, ytr, Xte, seed=seed)
            p, r, f, s = precision_recall_fscore_support(yte, pte, labels=CLASSES, zero_division=0)
            row = dict(model=model, strategy=strat, seed=seed,
                       train_acc=accuracy_score(ytr, ptr), test_acc=accuracy_score(yte, pte),
                       macro_f1=f1_score(yte, pte, labels=CLASSES, average="macro", zero_division=0),
                       train_macro_f1=f1_score(ytr, ptr, labels=CLASSES, average="macro"))
            for i, c in enumerate(CLASSES):
                row.update({f"P_{c}": p[i], f"R_{c}": r[i], f"F1_{c}": f[i]})
            rows.append(row)
            cms[f"{model}|{strat}|{seed}"] = confusion_matrix(yte, pte, labels=CLASSES).tolist()
            for c in ["R2L", "U2R", "DoS", "Probe"]:
                for nv in [False, True]:
                    m = (yte == c) & (novel == nv)
                    if m.sum():
                        novel_rows.append(dict(model=model, strategy=strat, seed=seed, cls=c,
                                               novel_attack_type=nv, n=int(m.sum()),
                                               recall=float((pte[m.to_numpy()] == c).mean())))
            print(f"{model:3s} {strat:12s} seed={seed} test_acc={row['test_acc']:.4f} "
                  f"macroF1={row['macro_f1']:.4f} ({time.time()-t:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"metrics_{TAG}.csv"), index=False)
json.dump(cms, open(os.path.join(OUT, f"cm_{TAG}.json"), "w"))
pd.DataFrame(novel_rows).to_csv(os.path.join(OUT, f"novel_{TAG}.csv"), index=False)
write_run_info(OUT, name=f"run_info_{TAG}.json", job=JOB)
print("DONE")