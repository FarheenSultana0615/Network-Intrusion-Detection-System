"""UNSW-NB15 loading and preprocessing for the official training/testing-set CSVs.

Mirrors the NSL-KDD preprocessing: one-hot encode proto/service/state, median-impute then min-max scale numeric
columns, select k features with chi-squared, all fit on the training file only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

CATEGORICAL = ["proto", "service", "state"]
DROP = ["id", "label", "attack_cat"]          # 'label' is the binary flag: dropped so it cannot leak the class
CLASS_ORDER = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis",
               "Backdoor", "Shellcode", "Worms"]


def load_unsw(path):
    """Return (features, attack_cat labels). Category names are normalised ('Backdoors' -> 'Backdoor')."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    y = df["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor", "": "Normal", "nan": "Normal"})
    unknown = sorted(set(y) - set(CLASS_ORDER))
    if unknown:
        raise ValueError(f"Unexpected attack_cat values in {path}: {unknown}")
    X = df.drop(columns=[c for c in DROP if c in df.columns]).replace([np.inf, -np.inf], np.nan)
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    return X, y


def make_preprocessor(numeric_cols, k=40):
    """Return a factory (so every fit gets a fresh, unfitted transformer)."""
    def factory():
        ct = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())]), numeric_cols),
        ])
        return Pipeline([("encode_scale", ct), ("select", SelectKBest(chi2, k=k))])
    return factory
