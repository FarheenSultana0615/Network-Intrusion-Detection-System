"""NSL-KDD pipeline: leakage-free preprocessing, 5-class labels, imbalance strategies."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

COLUMNS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
 "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
 "root_shell","su_attempted","num_root","num_file_creations","num_shells",
 "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
 "srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
 "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
 "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
 "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
 "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
 "label","difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]
CLASSES = ["normal", "DoS", "Probe", "R2L", "U2R"]

ATTACK_CATEGORY = {"normal": "normal"}
for cat, names in {
    "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm",
    "Probe": "satan ipsweep nmap portsweep mscan saint",
    "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock "
           "xsnoop snmpguess snmpgetattack httptunnel sendmail named",
    "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps",
}.items():
    for n in names.split():
        ATTACK_CATEGORY[n] = cat


def load_nsl_kdd(path):
    """Read an official KDDTrain+/KDDTest+ file -> (features df, 5-class label series)."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    unknown = set(df["label"]) - set(ATTACK_CATEGORY)
    if unknown:
        raise ValueError(f"Unmapped attack names: {unknown}")
    y = df["label"].map(ATTACK_CATEGORY)
    X = df.drop(columns=["label", "difficulty"])
    return X, y


def build_preprocessor(k=30):
    """One-hot + min-max scaling + chi2 selection. Everything is fit on TRAIN only;
    unseen categories in the test set are ignored (all-zero one-hot)."""
    numeric = [c for c in COLUMNS[:-2] if c not in CATEGORICAL]
    ct = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", MinMaxScaler(), numeric),
    ])
    # MinMax output is >= 0 on train, which chi2 requires; test values are clipped.
    return Pipeline([("encode_scale", ct), ("select", SelectKBest(chi2, k=k))])


def random_oversample(X, y, target, seed=0):
    """Duplicate minority rows (with replacement) until every class has >= `target` rows."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    extra = []
    for c in np.unique(y):
        ci = idx[y == c]
        if len(ci) < target:
            extra.append(rng.choice(ci, size=target - len(ci), replace=True))
    if extra:
        idx = np.concatenate([idx] + extra)
    return X[idx], y[idx]


def smote_oversample(X, y, target, k=5, seed=0):
    """SMOTE: add synthetic rows to every class below `target` by interpolating between a row and one of
    its k nearest same-class neighbours. Applied to the already encoded and scaled features, so one-hot
    columns of synthetic rows can be fractional (plain SMOTE, not SMOTE-NC)."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        need = target - len(idx)
        if need <= 0:
            continue
        if len(idx) < 2:                                   # cannot interpolate: fall back to duplication
            pick = rng.choice(idx, size=need, replace=True)
            Xs.append(X[pick]); ys.append(y[pick])
            continue
        Xc, kk = X[idx], min(k, len(idx) - 1)
        nbrs = NearestNeighbors(n_neighbors=kk + 1).fit(Xc).kneighbors(Xc, return_distance=False)[:, 1:]
        base = rng.integers(0, len(idx), size=need)
        other = nbrs[base, rng.integers(0, kk, size=need)]
        Xs.append(Xc[base] + rng.random((need, 1)) * (Xc[other] - Xc[base]))
        ys.append(np.full(need, c, dtype=y.dtype))
    return np.vstack(Xs), np.concatenate(ys)


def make_model(name, strategy, seed=0, converged=False):
    if name == "SVM":
        return SVC(kernel="rbf", class_weight="balanced" if strategy == "class_weight" else None,
                   random_state=seed)
    if name == "ANN":
        if converged:   # early stopping on a 10% internal split, up to 300 epochs
            return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True,
                                 validation_fraction=0.1, n_iter_no_change=10, random_state=seed)
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=False,
                             random_state=seed)
    raise ValueError(name)


def train_model(model_name, strategy, Xtr, ytr, seed=0, oversample_target=10000, converged=False, preprocessor=None):
    """Fit preprocessing + model on TRAIN only. Returns (preprocessor, model)."""
    pre = (preprocessor() if preprocessor else build_preprocessor()).fit(Xtr, ytr)
    A, y = pre.transform(Xtr), ytr.to_numpy()
    model = make_model(model_name, strategy, seed, converged)
    if strategy == "oversample":
        A, y = random_oversample(A, y, oversample_target, seed)
    elif strategy == "smote":
        A, y = smote_oversample(A, y, oversample_target, seed=seed)
    if strategy == "class_weight" and model_name == "ANN":
        counts = pd.Series(y).value_counts()
        w = pd.Series(y).map(len(y) / (len(counts) * counts)).to_numpy()
        model.fit(A, y, sample_weight=w)
    else:
        model.fit(A, y)
    return pre, model


def predict(pre, model, X):
    return model.predict(np.clip(pre.transform(X), 0, None))


def fit_predict(model_name, strategy, Xtr, ytr, Xte, seed=0, oversample_target=10000):
    """Convenience wrapper used by run_experiments.py: (pred_train, pred_test)."""
    pre, model = train_model(model_name, strategy, Xtr, ytr, seed, oversample_target)
    return predict(pre, model, Xtr), predict(pre, model, Xte)


def load_raw_attacks(path):
    """Raw attack name per row (e.g. 'neptune', 'apache2'); needed to tell seen from unseen types."""
    return pd.read_csv(path, header=None).iloc[:, 41].astype(str).str.strip().str.lower()
