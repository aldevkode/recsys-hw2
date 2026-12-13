from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from catboost import CatBoostClassifier

DROP = {"a", "c", "label", "u", "group", "rel_label", "pair_id"}


def build_examples(pairs: pd.DataFrame, P_hist: sp.csr_matrix, R_target: sp.csr_matrix,
                   max_anchors_per_user: int = 50, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    order = np.argsort(pairs["a"].to_numpy(), kind="stable")
    a_sorted = pairs["a"].to_numpy()[order]
    c_sorted = pairs["c"].to_numpy()[order]
    pid_sorted = pairs["pair_id"].to_numpy()[order]
    n_items = P_hist.shape[1]
    ptr = np.searchsorted(a_sorted, np.arange(n_items + 1))

    out_u, out_a, out_pid, out_lab = [], [], [], []
    for u in range(P_hist.shape[0]):
        anchors = P_hist.indices[P_hist.indptr[u]:P_hist.indptr[u + 1]]
        t0, t1 = R_target.indptr[u], R_target.indptr[u + 1]
        if t0 == t1 or len(anchors) == 0:
            continue
        if len(anchors) > max_anchors_per_user:
            anchors = rng.choice(anchors, max_anchors_per_user, replace=False)
        t_items = R_target.indices[t0:t1]
        t_vals = R_target.data[t0:t1]
        for a in anchors:
            cs = c_sorted[ptr[a]:ptr[a + 1]]
            if len(cs) == 0:
                continue
            hit = np.isin(cs, t_items, assume_unique=False)
            if not hit.any():
                continue
            pos = np.searchsorted(t_items, cs[hit])
            out_u.append(np.full(hit.sum(), u, np.int32))
            out_a.append(np.full(hit.sum(), a, np.int32))
            out_pid.append(pid_sorted[ptr[a]:ptr[a + 1]][hit])
            out_lab.append((t_vals[pos] > 0).astype(np.int8))
    return pd.DataFrame({"u": np.concatenate(out_u), "a": np.concatenate(out_a),
                         "pair_id": np.concatenate(out_pid), "label": np.concatenate(out_lab)})


def feature_cols(pairs: pd.DataFrame) -> list[str]:
    return [c for c in pairs.columns if c not in DROP and not c.startswith("attr")]


def train_attractiveness(pairs: pd.DataFrame, ex_train: pd.DataFrame, ex_val: pd.DataFrame,
                         seed: int = 42, iterations: int = 2000, max_train: int = 10_000_000,
                         task_type: str = "GPU"):
    feats = feature_cols(pairs)
    rng = np.random.default_rng(seed)
    tr = ex_train
    if len(tr) > max_train:
        tr = tr.iloc[rng.choice(len(tr), max_train, replace=False)]
    va = ex_val
    if len(va) > 2_000_000:
        va = va.iloc[rng.choice(len(va), 2_000_000, replace=False)]
    Xtr = pairs[feats].to_numpy()[tr["pair_id"].to_numpy()]
    Xva = pairs[feats].to_numpy()[va["pair_id"].to_numpy()]
    model = CatBoostClassifier(iterations=iterations, learning_rate=0.08, depth=8,
                               loss_function="Logloss", eval_metric="AUC",
                               random_seed=seed, task_type=task_type, verbose=200,
                               od_type="Iter", od_wait=100)
    model.fit(Xtr, tr["label"].to_numpy(), eval_set=(Xva, va["label"].to_numpy()),
              use_best_model=True)
    return model, feats


def predict(model, pairs: pd.DataFrame, feats: list[str], chunk: int = 5_000_000) -> np.ndarray:
    X = pairs[feats].to_numpy()
    out = np.empty(len(pairs), dtype=np.float32)
    for s in range(0, len(pairs), chunk):
        out[s:s + chunk] = model.predict_proba(X[s:s + chunk])[:, 1]
    return out
