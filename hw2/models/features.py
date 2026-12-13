from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Index:
    users: np.ndarray
    items: np.ndarray
    u_of: pd.Series
    i_of: pd.Series

    @property
    def n_users(self):
        return len(self.users)

    @property
    def n_items(self):
        return len(self.items)


def build_catalog(ds, min_likes: int = 5) -> tuple[Index, dict]:
    H = ds.part("H")
    likes = H[H["rating"] == 1].groupby("itemId").size()
    with_meta = set(ds.meta["itemId"].to_numpy())
    items = np.sort(likes[(likes >= min_likes) & likes.index.isin(with_meta)].index.to_numpy())
    users = np.sort(ds.train["userId"].unique())
    idx = Index(users=users, items=items,
                u_of=pd.Series(np.arange(len(users)), index=users),
                i_of=pd.Series(np.arange(len(items)), index=items))
    stats = {
        "items_in_train": int(ds.train["itemId"].nunique()),
        "items_with_like_in_H": int(len(likes)),
        "catalog_items": int(len(items)),
        "users": int(len(users)),
    }
    return idx, stats


def matrix(df: pd.DataFrame, idx: Index, value: str = "binary_like") -> sp.csr_matrix:
    d = df[df["itemId"].isin(idx.i_of.index)]
    if value == "binary_like":
        d = d[d["rating"] == 1]
        v = np.ones(len(d), np.float32)
    elif value == "binary_dislike":
        d = d[d["rating"] != 1]
        v = np.ones(len(d), np.float32)
    elif value == "signed":
        v = np.where(d["rating"].to_numpy() == 1, 1.0, -1.0).astype(np.float32)
    elif value == "seen":
        v = np.ones(len(d), np.float32)
    else:
        raise ValueError(value)
    r = idx.u_of.reindex(d["userId"].to_numpy()).to_numpy()
    c = idx.i_of.reindex(d["itemId"].to_numpy()).to_numpy()
    m = sp.csr_matrix((v, (r, c)), shape=(idx.n_users, idx.n_items))
    m.sum_duplicates()
    m.sort_indices()
    return m


def item_stats(P: sp.csr_matrix, N: sp.csr_matrix, prior: float = 20.0) -> pd.DataFrame:
    likes = np.asarray(P.sum(0)).ravel()
    dislikes = np.asarray(N.sum(0)).ravel()
    glob = likes.sum() / max(likes.sum() + dislikes.sum(), 1)
    return pd.DataFrame({
        "likes": likes, "dislikes": dislikes,
        "ctr": (likes + prior * glob) / (likes + dislikes + prior),
        "log_views": np.log1p(likes + dislikes),
    })


def merge_sources(frames: list[pd.DataFrame]) -> pd.DataFrame:
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["a", "c"], how="outer")
    rank_cols = [c for c in out.columns if c.endswith("_rank")]
    out[rank_cols] = out[rank_cols].fillna(0).astype(np.int16)
    out["n_sources"] = (out[rank_cols] > 0).sum(1).astype(np.int8)
    out = out[out["a"] != out["c"]]
    return out.sort_values(["a", "c"]).reset_index(drop=True)
