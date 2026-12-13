from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from catboost import CatBoostRanker, Pool


def gen_score(pairs: pd.DataFrame, rank_cols: list[str]) -> np.ndarray:
    s = np.zeros(len(pairs), np.float32)
    for col in rank_cols:
        r = pairs[col].to_numpy().astype(np.float32)
        v = np.where(r > 0, 1.0 / np.log2(1.0 + np.maximum(r, 1)), 0.0)
        s = np.maximum(s, v)
    return s


class PairIndex:

    def __init__(self, pairs: pd.DataFrame, value_cols: list[str], n_items: int,
                 device: str = "cuda"):
        order = np.argsort(pairs["a"].to_numpy(), kind="stable")
        a = pairs["a"].to_numpy()[order]
        self.ptr = torch.from_numpy(np.searchsorted(a, np.arange(n_items + 1)).astype(np.int64)).to(device)
        self.c = torch.from_numpy(pairs["c"].to_numpy()[order].astype(np.int64)).to(device)
        self.V = torch.from_numpy(pairs[value_cols].to_numpy(np.float32)[order]).to(device)
        self.cols = list(value_cols)
        self.n_items = n_items
        self.device = device


def user_candidates(anchors: sp.csr_matrix, index: PairIndex, exclude: sp.csr_matrix,
                    M: int = 300, order_col: str = "gen", user_batch: int = 256) -> pd.DataFrame:
    dev, n_items = index.device, index.n_items
    oc = index.cols.index(order_col)
    out = []
    for s in range(0, anchors.shape[0], user_batch):
        blk = anchors[s:s + user_batch].tocoo()
        if blk.nnz == 0:
            continue
        uu = torch.from_numpy(blk.row.astype(np.int64)).to(dev)
        aa = torch.from_numpy(blk.col.astype(np.int64)).to(dev)
        lens = index.ptr[aa + 1] - index.ptr[aa]
        keep = lens > 0
        uu, aa, lens = uu[keep], aa[keep], lens[keep]
        if len(uu) == 0:
            continue
        rep_u = torch.repeat_interleave(uu, lens)
        start = torch.repeat_interleave(index.ptr[aa], lens)
        offs = torch.arange(len(rep_u), device=dev) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
        pidx = start + offs
        cc = index.c[pidx]
        key = rep_u * n_items + cc
        uniq, inv = torch.unique(key, return_inverse=True)
        n = len(uniq)
        vals = index.V[pidx]
        F = vals.shape[1]
        s_sum = torch.zeros(n, F, device=dev).index_add_(0, inv, vals)
        s_max = torch.full((n, F), -1e9, device=dev).scatter_reduce_(
            0, inv[:, None].expand(-1, F), vals, reduce="amax", include_self=True)
        cnt = torch.zeros(n, device=dev).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
        u_loc = uniq // n_items
        c_loc = uniq % n_items
        ex = exclude[s:s + user_batch]
        ex_keys = torch.from_numpy((ex.tocoo().row.astype(np.int64) * n_items
                                    + ex.tocoo().col.astype(np.int64))).to(dev)
        seen = torch.isin(uniq, ex_keys)
        score = s_sum[:, oc].masked_fill(seen, -1.0)
        order = torch.argsort(score, descending=True, stable=True)
        order = order[torch.argsort(u_loc[order], stable=True)]
        u_sorted = u_loc[order]
        first = torch.searchsorted(u_sorted, u_sorted, side="left")
        rank = torch.arange(len(order), device=dev) - first
        sel = order[(rank < M) & (score[order] > -1.0)]
        rec = {"u": (u_loc[sel] + s).cpu().numpy().astype(np.int32),
               "c": c_loc[sel].cpu().numpy().astype(np.int32),
               "n_anchors": cnt[sel].cpu().numpy()}
        for j, col in enumerate(index.cols):
            rec[f"sum_{col}"] = s_sum[sel, j].cpu().numpy()
            rec[f"max_{col}"] = s_max[sel, j].cpu().numpy()
        out.append(pd.DataFrame(rec))
    return pd.concat(out, ignore_index=True)


def train_ranker(train_df: pd.DataFrame, val_df: pd.DataFrame, feats: list[str],
                 seed: int = 42, iterations: int = 3000, task_type: str = "GPU"):
    def pool(d):
        d = d.sort_values("u", kind="stable")
        return Pool(d[feats].to_numpy(np.float32), label=d["label"].to_numpy(),
                    group_id=d["u"].to_numpy())
    model = CatBoostRanker(iterations=iterations, learning_rate=0.05, depth=8,
                           loss_function="YetiRank", eval_metric="NDCG:top=10",
                           random_seed=seed, task_type=task_type, verbose=250,
                           metric_period=50, od_type="Iter", od_wait=200)
    model.fit(pool(train_df), eval_set=pool(val_df), use_best_model=True)
    return model


def topk_per_user(df: pd.DataFrame, score_col: str, k: int = 10) -> dict:
    d = df.sort_values(["u", score_col], ascending=[True, False], kind="stable")
    d = d.groupby("u", sort=False).head(k)
    return d.groupby("u", sort=False)["c"].agg(list).to_dict()
