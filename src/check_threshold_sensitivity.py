"""Diagnostic: how sensitive is TPR@5%FPR for the Mahalanobis score? Run: python src/check_threshold_sensitivity.py"""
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
    print(f"FPR {q:.3f}: TPR(all unseen) {np.interp(q, f, t):.3f}")
seen_s = s[~un]
lo, hi = np.quantile(seen_s, .95), np.quantile(seen_s, .933)
print("test-seen 95th pct score:", round(lo, 2), "| validation threshold:", round(det.thresholds["mahalanobis"], 2))
raw = rte.to_numpy()
for a in ["apache2", "processtable", "mscan"]:
    m = raw == a
    print(a, "score quantiles 10/50/90:", np.round(np.quantile(s[m], [.1, .5, .9]), 1))
