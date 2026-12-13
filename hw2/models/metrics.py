from __future__ import annotations

import numpy as np
import pandas as pd


def _discounts(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, k + 2))


def ndcg_recall_at_k(recs: dict, targets: dict, k: int = 10) -> dict:
    disc = _discounts(k)
    nd, rc, hr = [], [], []
    for u, tgt in targets.items():
        if not tgt:
            continue
        rec = list(recs.get(u, ()))[:k]
        hits = np.fromiter((r in tgt for r in rec), dtype=bool, count=len(rec))
        dcg = float((hits * disc[: len(rec)]).sum())
        idcg = float(disc[: min(len(tgt), k)].sum())
        nd.append(dcg / idcg)
        rc.append(hits.sum() / len(tgt))
        hr.append(float(hits.any()))
    return {f"NDCG@{k}": float(np.mean(nd)), f"Recall@{k}": float(np.mean(rc)),
            f"HitRate@{k}": float(np.mean(hr)), "users": len(nd)}


def recall_of_candidates(cands: dict, targets: dict) -> float:
    vals = []
    for u, tgt in targets.items():
        if tgt:
            c = cands.get(u, ())
            c = c if isinstance(c, (set, frozenset)) else set(c)
            vals.append(len(tgt & c) / len(tgt))
    return float(np.mean(vals))


def grouped_ndcg(df: pd.DataFrame, group_cols, score_col: str, label_col: str = "label",
                 k: int = 10) -> float:
    disc = _discounts(k)
    out = []
    d = df[list(group_cols) + [score_col, label_col]].sort_values(
        list(group_cols) + [score_col], ascending=[True] * len(group_cols) + [False])
    for _, g in d.groupby(list(group_cols), sort=False):
        lab = g[label_col].to_numpy()
        if lab.sum() == 0:
            continue
        top = lab[:k]
        dcg = (top * disc[: len(top)]).sum()
        ideal = np.sort(lab)[::-1][:k]
        out.append(dcg / (ideal * disc[: len(ideal)]).sum())
    return float(np.mean(out)) if out else float("nan")


def grouped_ndcg_fast(group_ids: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                      k: int = 10) -> float:
    disc = np.concatenate([_discounts(k), np.zeros(1)])
    order = np.lexsort((-scores, group_ids))
    g, lab = group_ids[order], labels[order].astype(np.float64)
    start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    pos_in_group = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
    w = disc[np.minimum(pos_in_group, k)]
    dcg = np.add.reduceat(lab * w, start)
    order_i = np.lexsort((-lab, g))
    lab_i = lab[order_i]
    idcg = np.add.reduceat(lab_i * w, start)
    mask = idcg > 0
    return float((dcg[mask] / idcg[mask]).mean())
