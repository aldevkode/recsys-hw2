from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from . import features as F
from . import i2i
from . import text as T


@dataclass
class Config:
    data_dir: str = "data/zen_dataset"
    art_dir: str = "artifacts"
    seed: int = 42
    min_likes: int = 5
    k_als: int = 50
    k_lgcn: int = 50
    k_text: int = 50
    k_colike: int = 50
    colike_min_support: int = 3
    als_factors: int = 128
    als_iters: int = 20
    lgcn_dim: int = 128
    lgcn_layers: int = 3
    lgcn_epochs: int = 20
    encoder: str = T.ENCODER
    M: int = 300
    rel_threshold: float | None = None
    device: str = "cuda"

    def path(self, name: str) -> str:
        os.makedirs(self.art_dir, exist_ok=True)
        return os.path.join(self.art_dir, name)


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"[{self.name}] {time.time() - self.t:.1f}s", flush=True)


def build_matrices(ds, idx: F.Index) -> dict:
    tr = ds.train
    m = {
        "P_H": F.matrix(tr[tr.part == "H"], idx, "binary_like"),
        "N_H": F.matrix(tr[tr.part == "H"], idx, "binary_dislike"),
        "seen_H": F.matrix(tr[tr.part == "H"], idx, "seen"),
        "S_A": F.matrix(tr[tr.part == "A"], idx, "signed"),
        "S_R": F.matrix(tr[tr.part == "R"], idx, "signed"),
        "S_V": F.matrix(tr[tr.part == "V"], idx, "signed"),
        "P_train": F.matrix(tr, idx, "binary_like"),
        "seen_train": F.matrix(tr, idx, "seen"),
    }
    return m


def text_features(ds, idx: F.Index, cfg: Config):
    p_emb, p_tfidf = cfg.path("text_emb.npy"), cfg.path("tfidf.npz")
    if os.path.exists(p_emb) and os.path.exists(p_tfidf):
        return np.load(p_emb), sp.load_npz(p_tfidf)
    texts = T.item_texts(ds.meta, idx.items)
    with Timer("encoder"):
        emb = T.encode(texts, cfg.encoder, device=cfg.device)
    with Timer("tfidf"):
        X = T.tfidf_matrix(texts)
    np.save(p_emb, emb)
    sp.save_npz(p_tfidf, X)
    return emb, X


def build_sources(mats: dict, text_emb: np.ndarray, cfg: Config) -> dict:
    p = cfg.path("sources.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}
    P = mats["P_H"]
    out = {}
    with Timer("als"):
        als = i2i.train_als(P, factors=cfg.als_factors, iterations=cfg.als_iters, seed=cfg.seed)
        out["als_item"] = np.asarray(als.item_factors, dtype=np.float32)
        out["als_user"] = np.asarray(als.user_factors, dtype=np.float32)
    with Timer("lightgcn"):
        ue, ie = i2i.train_lightgcn(P, dim=cfg.lgcn_dim, layers=cfg.lgcn_layers,
                                    epochs=cfg.lgcn_epochs, device=cfg.device, seed=cfg.seed)
        out["lgcn_item"], out["lgcn_user"] = ie.astype(np.float32), ue.astype(np.float32)
    with Timer("knn"):
        out["als_idx"], out["als_val"] = i2i.topk_cosine(out["als_item"], cfg.k_als, cfg.device)
        out["lgcn_idx"], out["lgcn_val"] = i2i.topk_cosine(out["lgcn_item"], cfg.k_lgcn, cfg.device)
        out["text_idx"], out["text_val"] = i2i.topk_cosine(text_emb, cfg.k_text, cfg.device)
    with Timer("colike"):
        co = i2i.CoLike(P, mats["N_H"], cfg.device)
        out["colike_idx"], out["colike_val"] = co.topk(cfg.k_colike, cfg.colike_min_support)
        co.free()
    np.savez(p, **out)
    return out


def build_pairs(src: dict, mats: dict, text_emb: np.ndarray, tfidf: sp.csr_matrix,
                cfg: Config) -> pd.DataFrame:
    p = cfg.path("pairs.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    frames = []
    for name in ("als", "lgcn", "text", "colike"):
        idx_, val_ = src[f"{name}_idx"], src[f"{name}_val"]
        f = i2i.to_pairs(idx_, val_, name)
        if name == "colike":
            f = f[val_.ravel() > 0]
        frames.append(f)
    pairs = F.merge_sources(frames)
    a, c = pairs["a"].to_numpy(), pairs["c"].to_numpy()
    with Timer("pair features"):
        pairs["als_cos"] = T.pair_cosine_dense(_norm(src["als_item"]), a, c)
        pairs["lgcn_cos"] = T.pair_cosine_dense(_norm(src["lgcn_item"]), a, c)
        pairs["text_cos"] = T.pair_cosine_dense(text_emb, a, c)
        pairs["lex_cos"] = T.pair_cosine_sparse(tfidf, a, c)
        co = i2i.CoLike(mats["P_H"], mats["N_H"], cfg.device)
        for k, v in co.gather(a, c).items():
            pairs[k] = v
        co.free()
        st = F.item_stats(mats["P_H"], mats["N_H"])
        for side, ids in (("a", a), ("c", c)):
            pairs[f"{side}_likes"] = st["likes"].to_numpy()[ids].astype(np.float32)
            pairs[f"{side}_ctr"] = st["ctr"].to_numpy()[ids].astype(np.float32)
            pairs[f"{side}_log_views"] = st["log_views"].to_numpy()[ids].astype(np.float32)
        pairs["pop_ratio"] = np.log1p(pairs["c_likes"]) - np.log1p(pairs["a_likes"])
        pairs["lift"] = pairs["colike_rate"] / pairs["c_ctr"].clip(lower=1e-4)
    pairs.to_parquet(p)
    return pairs


def _norm(E: np.ndarray) -> np.ndarray:
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def save_cfg(cfg: Config):
    import json
    with open(cfg.path("config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)


def targets_from(S: sp.csr_matrix, exclude: sp.csr_matrix | None = None) -> dict:
    out = {}
    for u in range(S.shape[0]):
        row = S.indices[S.indptr[u]:S.indptr[u + 1]][S.data[S.indptr[u]:S.indptr[u + 1]] > 0]
        if exclude is not None and len(row):
            ex = exclude.indices[exclude.indptr[u]:exclude.indptr[u + 1]]
            row = np.setdiff1d(row, ex, assume_unique=True)
        if len(row):
            out[u] = set(row.tolist())
    return out


def cands_to_sets(cands: pd.DataFrame) -> dict:
    return cands.groupby("u", sort=False)["c"].agg(lambda s: set(s.tolist())).to_dict()


def user_features(cands: pd.DataFrame, anchors: sp.csr_matrix, seen: sp.csr_matrix,
                  src: dict, P_fold: sp.csr_matrix, item_st: pd.DataFrame,
                  reg: float = 0.05) -> pd.DataFrame:
    u = cands["u"].to_numpy()
    c = cands["c"].to_numpy()
    n_likes = np.asarray(anchors.sum(1)).ravel()
    n_seen = np.asarray(seen.sum(1)).ravel()
    df = pd.DataFrame(index=cands.index)
    df["u_likes"] = n_likes[u].astype(np.float32)
    df["u_seen"] = n_seen[u].astype(np.float32)
    df["u_like_rate"] = (n_likes[u] / np.maximum(n_seen[u], 1)).astype(np.float32)
    for col in ("likes", "ctr", "log_views"):
        df[f"c_{col}"] = item_st[col].to_numpy()[c].astype(np.float32)
    df["frac_anchors"] = (cands["n_anchors"].to_numpy() / np.maximum(n_likes[u], 1)).astype(np.float32)

    Y = torch.from_numpy(src["als_item"]).cuda()
    G = Y.T @ Y + reg * torch.eye(Y.shape[1], device="cuda")
    Ginv = torch.linalg.inv(G)
    L = torch.from_numpy(_norm(src["lgcn_item"])).cuda()
    als_s = np.empty(len(cands), np.float32)
    lg_s = np.empty(len(cands), np.float32)
    order = np.argsort(u, kind="stable")
    us, cs = u[order], c[order]
    bounds = np.searchsorted(us, np.arange(0, anchors.shape[0] + 4096, 4096))
    for bi in range(len(bounds) - 1):
        lo, hi = bounds[bi], bounds[bi + 1]
        if lo == hi:
            continue
        ub = us[lo:hi]
        u0 = bi * 4096
        A = torch.from_numpy(P_fold[u0:u0 + 4096].toarray()).cuda()
        Xu = (A @ Y) @ Ginv
        Lu = torch.nn.functional.normalize(A @ L, dim=1)
        ul = torch.from_numpy((ub - u0).astype(np.int64)).cuda()
        cl = torch.from_numpy(cs[lo:hi].astype(np.int64)).cuda()
        als_s[order[lo:hi]] = (Xu[ul] * Y[cl]).sum(1).cpu().numpy()
        lg_s[order[lo:hi]] = (Lu[ul] * L[cl]).sum(1).cpu().numpy()
    df["als_score"] = als_s
    df["lgcn_score"] = lg_s
    return df


def label_candidates(cands: pd.DataFrame, S_target: sp.csr_matrix,
                     drop: sp.csr_matrix | None = None) -> pd.DataFrame:
    u, c = cands["u"].to_numpy(), cands["c"].to_numpy()
    lab = np.asarray(S_target[u, c]).ravel()
    out = cands.assign(label=(lab > 0).astype(np.int8))
    if drop is not None:
        d = np.asarray(drop[u, c]).ravel() != 0
        out = out[~d]
    return out


def df_cached(path: str, fn) -> pd.DataFrame:
    if os.path.exists(path):
        print(f"(из кеша: {os.path.basename(path)})")
        return pd.read_parquet(path)
    df = fn()
    df.to_parquet(path)
    return df


def cb_cached(path: str, fn, cls):
    import json
    fpath = path + ".feats.json"
    if os.path.exists(path) and os.path.exists(fpath):
        print(f"(из кеша: {os.path.basename(path)})")
        model = cls()
        model.load_model(path)
        with open(fpath) as f:
            return model, json.load(f)
    model, feats = fn()
    model.save_model(path)
    with open(fpath, "w") as f:
        json.dump(list(feats), f)
    return model, list(feats)
