from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


def topk_cosine(E: np.ndarray, k: int, device: str = "cuda", chunk: int = 4096,
                exclude_self: bool = True) -> tuple[np.ndarray, np.ndarray]:
    T = torch.from_numpy(E).to(device, torch.float32)
    T = torch.nn.functional.normalize(T, dim=1)
    idx = np.empty((len(E), k), dtype=np.int32)
    val = np.empty((len(E), k), dtype=np.float32)
    for s in range(0, len(E), chunk):
        sim = T[s:s + chunk] @ T.T
        if exclude_self:
            r = torch.arange(sim.shape[0], device=device)
            sim[r, r + s] = -2.0
        v, i = sim.topk(k, dim=1)
        idx[s:s + chunk], val[s:s + chunk] = i.cpu().numpy(), v.cpu().numpy()
    return idx, val


def to_pairs(idx: np.ndarray, val: np.ndarray, source: str) -> pd.DataFrame:
    n, k = idx.shape
    return pd.DataFrame({
        "a": np.repeat(np.arange(n, dtype=np.int32), k),
        "c": idx.ravel(),
        f"{source}_rank": np.tile(np.arange(1, k + 1, dtype=np.int16), n),
    })


def train_als(P: sp.csr_matrix, factors: int = 128, reg: float = 0.05,
              alpha: float = 20.0, iterations: int = 20, seed: int = 42):
    from implicit.gpu import HAS_CUDA
    from implicit.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(factors=factors, regularization=reg, alpha=alpha,
                                    iterations=iterations, random_state=seed,
                                    use_gpu=HAS_CUDA, calculate_training_loss=False)
    model.fit(P.astype(np.float32))
    if HAS_CUDA:
        model = model.to_cpu()
    return model


class LightGCN(torch.nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 128, layers: int = 3):
        super().__init__()
        self.n_users, self.n_items, self.layers = n_users, n_items, layers
        self.emb = torch.nn.Embedding(n_users + n_items, dim)
        torch.nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, A: torch.Tensor) -> torch.Tensor:
        x = self.emb.weight
        out = x
        for _ in range(self.layers):
            x = torch.sparse.mm(A, x)
            out = out + x
        return out / (self.layers + 1)


def _norm_adj(P: sp.csr_matrix, device: str) -> torch.Tensor:
    nu, ni = P.shape
    A = sp.bmat([[None, P], [P.T, None]], format="coo", dtype=np.float32)
    deg = np.asarray(A.sum(axis=1)).ravel()
    d = np.power(np.maximum(deg, 1e-9), -0.5)
    vals = d[A.row] * A.data * d[A.col]
    ind = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
    t = torch.sparse_coo_tensor(ind, torch.from_numpy(vals.astype(np.float32)), (nu + ni, nu + ni))
    return t.coalesce().to(device)


def train_lightgcn(P: sp.csr_matrix, dim: int = 128, layers: int = 3, epochs: int = 30,
                   batch_size: int = 65536, lr: float = 2e-3, reg: float = 1e-4,
                   device: str = "cuda", seed: int = 42, log=print) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nu, ni = P.shape
    A = _norm_adj(P, device)
    model = LightGCN(nu, ni, dim, layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    coo = P.tocoo()
    users_all, items_all = coo.row.astype(np.int64), coo.col.astype(np.int64)
    n = len(users_all)
    steps = max(1, n // batch_size)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(steps):
            b = perm[s * batch_size:(s + 1) * batch_size]
            u = torch.from_numpy(users_all[b]).to(device)
            i = torch.from_numpy(items_all[b]).to(device)
            j = torch.randint(0, ni, (len(b),), device=device)
            X = model.propagate(A)
            eu, ei, ej = X[u], X[nu + i], X[nu + j]
            x0 = model.emb.weight
            loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
            loss = loss + reg * (x0[u].pow(2).sum() + x0[nu + i].pow(2).sum()
                                 + x0[nu + j].pow(2).sum()) / len(b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        if log and (ep % 5 == 0 or ep == epochs - 1):
            log(f"lightgcn epoch {ep}: loss {tot / steps:.4f}")
    with torch.no_grad():
        X = model.propagate(A).float().cpu().numpy()
    return X[:nu], X[nu:]


class CoLike:

    def __init__(self, P: sp.csr_matrix, N: sp.csr_matrix, device: str = "cuda",
                 prior: float = 5.0, block: int = 4096):
        self.P = torch.from_numpy(P.toarray()).to(device, torch.float16)
        self.N = torch.from_numpy(N.toarray()).to(device, torch.float16)
        likes = self.P.float().sum(0)
        views = likes + self.N.float().sum(0)
        self.ctr = (likes + 1.0) / (views + 10.0)
        self.prior, self.block, self.device = prior, block, device
        self.n_items = P.shape[1]

    def block_mats(self, lo: int, hi: int):
        Pa = self.P[:, lo:hi]
        pp = (Pa.T @ self.P).float()
        pn = (Pa.T @ self.N).float()
        rate = (pp + self.prior * self.ctr[None, :]) / (pp + pn + self.prior)
        r = torch.arange(hi - lo, device=self.device)
        rate[r, r + lo] = 0.0
        return pp, pn, rate

    def topk(self, k: int, min_support: int = 3):
        idx = np.empty((self.n_items, k), np.int32)
        val = np.empty((self.n_items, k), np.float32)
        for lo in range(0, self.n_items, self.block):
            hi = min(lo + self.block, self.n_items)
            pp, pn, rate = self.block_mats(lo, hi)
            rate = rate.masked_fill((pp + pn) < min_support, 0.0)
            v, i = rate.topk(k, dim=1)
            idx[lo:hi], val[lo:hi] = i.cpu().numpy(), v.cpu().numpy()
        return idx, val

    def gather(self, a: np.ndarray, c: np.ndarray) -> dict:
        out = {k: np.zeros(len(a), np.float32) for k in ("co_like", "co_dislike", "colike_rate")}
        order = np.argsort(a, kind="stable")
        a_s = a[order]
        for lo in range(0, self.n_items, self.block):
            hi = min(lo + self.block, self.n_items)
            s0, s1 = np.searchsorted(a_s, [lo, hi])
            if s0 == s1:
                continue
            sel = order[s0:s1]
            ta = torch.from_numpy((a[sel] - lo).astype(np.int64)).to(self.device)
            tc = torch.from_numpy(c[sel].astype(np.int64)).to(self.device)
            pp, pn, rate = self.block_mats(lo, hi)
            out["co_like"][sel] = pp[ta, tc].cpu().numpy()
            out["co_dislike"][sel] = pn[ta, tc].cpu().numpy()
            out["colike_rate"][sel] = rate[ta, tc].cpu().numpy()
        return out

    def free(self):
        del self.P, self.N
        torch.cuda.empty_cache()
