"""Diagnostic: how sensitive is TPR@5%FPR for the Mahalanobis score?
Run: python src/check_threshold_sensitivity.py   (writes results/openset/threshold_sensitivity.txt)"""
_lines = []
def out(*a):
    t = " ".join(str(x) for x in a)
    print(t); _lines.append(t)
import sys, os, warnings; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_curve
from pipeline import load_nsl_kdd, load_raw_attacks
from openset import OpenSetDetector, unseen_mask
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
Xtr, ytr = load_nsl_kdd(f"{D}/KDDTrain+.txt"); Xte, yte = load_nsl_kdd(f"{D}/KDDTest+.txt")
rtr, rte = load_raw_attacks(f"{D}/KDDTrain+.txt"), load_raw_attacks(f"{D}/KDDTest+.txt")
un = unseen_mask(rtr, rte)
det = OpenSetDetector(0).fit(Xtr, ytr)
s = det.evaluate(Xte)["scores"]["mahalanobis"]
f, t, th = roc_curve(un.astype(int), s)
for q in [.03, .04, .05, .06, .067, .08, .10]:
    out(f"FPR {q:.3f}: TPR(all unseen) {np.interp(q, f, t):.3f}")
seen_s = s[~un]
lo, hi = np.quantile(seen_s, .95), np.quantile(seen_s, .933)
out("test-seen 95th pct score:", round(lo, 2), "| validation threshold:", round(det.thresholds["mahalanobis"], 2))
raw = rte.to_numpy()
for a in ["apache2", "processtable", "mscan"]:
    m = raw == a
    out(a, "score quantiles 10/50/90:", np.round(np.quantile(s[m], [.1, .5, .9]), 1))
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.makedirs(os.path.join(root, "results", "openset"), exist_ok=True)
open(os.path.join(root, "results", "openset", "threshold_sensitivity.txt"), "w", encoding="utf-8").write("\n".join(_lines) + "\n")