from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

LABEL_SOURCES = ("text_cos", "lex_cos")
EXCLUDE = set(LABEL_SOURCES) | {"text_rank", "gen", "n_sources", "a", "c", "label", "group", "rel_label", "pair_id"}


def auto_label(pairs: pd.DataFrame, hi_q: float = 0.7, lo_q: float = 0.3) -> tuple[pd.Series, dict]:
    th = {}
    pos = np.ones(len(pairs), bool)
    neg = np.ones(len(pairs), bool)
    for col in LABEL_SOURCES:
        hi, lo = pairs[col].quantile(hi_q), pairs[col].quantile(lo_q)
        th[col] = (float(lo), float(hi))
        pos &= pairs[col].to_numpy() >= hi
        neg &= pairs[col].to_numpy() <= lo
    lab = pd.Series(np.full(len(pairs), -1, np.int8), index=pairs.index)
    lab[pos] = 1
    lab[neg] = 0
    return lab, th


def feature_cols(pairs: pd.DataFrame) -> list[str]:
    return [c for c in pairs.columns if c not in EXCLUDE and not c.endswith("_rank")
            and not c.startswith("attr") and not c.startswith("rel")]


def anchor_split(n_items: int, seed: int = 42, test_frac: float = 0.2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(n_items) < test_frac


def train_relevance(pairs: pd.DataFrame, labels: pd.Series, test_anchor: np.ndarray,
                    seed: int = 42, max_train: int = 3_000_000, iterations: int = 1500,
                    task_type: str = "GPU"):
    feats = feature_cols(pairs)
    lab = labels.to_numpy()
    is_test = test_anchor[pairs["a"].to_numpy()]
    tr = np.flatnonzero((lab >= 0) & ~is_test)
    te = np.flatnonzero((lab >= 0) & is_test)
    rng = np.random.default_rng(seed)
    if len(tr) > max_train:
        tr = rng.choice(tr, max_train, replace=False)
    model = CatBoostClassifier(iterations=iterations, learning_rate=0.08, depth=8,
                               loss_function="Logloss", eval_metric="AUC",
                               random_seed=seed, task_type=task_type, verbose=200,
                               od_type="Iter", od_wait=100)
    X = pairs[feats]
    model.fit(X.iloc[tr], lab[tr], eval_set=(X.iloc[te], lab[te]), use_best_model=True)
    return model, feats, tr, te


def predict(model, pairs: pd.DataFrame, feats: list[str], chunk: int = 5_000_000) -> np.ndarray:
    out = np.empty(len(pairs), dtype=np.float32)
    for s in range(0, len(pairs), chunk):
        out[s:s + chunk] = model.predict_proba(pairs[feats].iloc[s:s + chunk])[:, 1]
    return out
