from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

PARTS = ("H", "A", "R", "V")
DEFAULT_FRACS = {"H": 0.6, "A": 0.15, "R": 0.15, "V": 0.10}


_TBL = str.maketrans({ch: " " for ch in "{}':,"})


def _parse(s) -> np.ndarray:
    if not isinstance(s, str) or len(s) <= 2:
        return np.empty(0, np.int64)
    return np.fromstring(s.translate(_TBL), dtype=np.int64, sep=" ")


def load_ratings(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, index_col=0, dtype={"userId": np.int64})
    rows = []
    for split in ("train", "test"):
        arrs = [_parse(s) for s in raw[f"{split}Ratings"]]
        lens = np.fromiter((len(a) // 2 for a in arrs), dtype=np.int64, count=len(arrs))
        flat = np.concatenate(arrs) if arrs else np.empty(0, np.int64)
        users = np.repeat(raw["userId"].to_numpy(), lens)
        rows.append(pd.DataFrame({"userId": users, "itemId": flat[0::2],
                                  "rating": flat[1::2].astype(np.int8), "split": split}))
    return pd.concat(rows, ignore_index=True)


def load_meta(path: str) -> pd.DataFrame:
    meta = pd.read_csv(path, index_col=0, dtype={"itemId": np.int64})
    meta["title"] = meta["title"].fillna("")
    meta["content"] = meta["content"].fillna("")
    return meta.drop_duplicates("itemId").reset_index(drop=True)


def _hash01(seed: int, users: np.ndarray, items: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return _mix(seed, users, items)


def _mix(seed: int, users: np.ndarray, items: np.ndarray) -> np.ndarray:
    x = users.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    x ^= items.astype(np.uint64) + np.uint64(seed) * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def assign_parts(train: pd.DataFrame, seed: int = 42, fracs: dict | None = None) -> pd.Series:
    fracs = fracs or DEFAULT_FRACS
    u = _hash01(seed, train["userId"].to_numpy(), train["itemId"].to_numpy())
    edges = np.cumsum([fracs[p] for p in PARTS])
    idx = np.searchsorted(edges, u, side="right").clip(0, len(PARTS) - 1)
    return pd.Series(np.asarray(PARTS)[idx], index=train.index, name="part")


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    meta: pd.DataFrame

    def part(self, *parts: str) -> pd.DataFrame:
        return self.train[self.train["part"].isin(parts)]


def build_dataset(data_dir: str, seed: int = 42, cache_dir: str | None = None) -> Dataset:
    cache_dir = cache_dir or os.path.join(data_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    rpath = os.path.join(cache_dir, "ratings.parquet")
    mpath = os.path.join(cache_dir, "meta.parquet")
    if os.path.exists(rpath):
        ratings = pd.read_parquet(rpath)
    else:
        ratings = load_ratings(os.path.join(data_dir, "user_ratings.gz"))
        ratings.to_parquet(rpath)
    if os.path.exists(mpath):
        meta = pd.read_parquet(mpath)
    else:
        meta = load_meta(os.path.join(data_dir, "item_meta.gz"))
        meta.to_parquet(mpath)
    train = ratings[ratings["split"] == "train"].drop(columns="split").reset_index(drop=True)
    test = ratings[ratings["split"] == "test"].drop(columns="split").reset_index(drop=True)
    train["part"] = assign_parts(train, seed)
    return Dataset(train=train, test=test, meta=meta)
