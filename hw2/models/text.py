from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

ENCODER = "intfloat/multilingual-e5-base"


def item_texts(meta, item_ids: np.ndarray, max_chars: int = 1500) -> list[str]:
    m = meta.set_index("itemId").reindex(item_ids)
    t = m["title"].fillna("").astype(str)
    c = m["content"].fillna("").astype(str).str.slice(0, max_chars)
    return (t + ". " + c).str.strip().tolist()


def encode(texts: list[str], model_name: str = ENCODER, batch_size: int = 256,
           device: str = "cuda", max_seq_length: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()
    prefix = "passage: " if "e5" in model_name else ""
    emb = model.encode([prefix + t for t in texts], batch_size=batch_size,
                       normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    return emb.astype(np.float32)


def tfidf_matrix(texts: list[str], max_features: int = 200_000) -> sp.csr_matrix:
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=3,
                          max_df=0.3, sublinear_tf=True, lowercase=True,
                          token_pattern=r"(?u)\b[^\W\d_]{3,}\b", dtype=np.float32)
    return vec.fit_transform(texts).tocsr()


def pair_cosine_sparse(X: sp.csr_matrix, a: np.ndarray, b: np.ndarray,
                       chunk: int = 2_000_000) -> np.ndarray:
    out = np.empty(len(a), dtype=np.float32)
    for s in range(0, len(a), chunk):
        A, B = X[a[s:s + chunk]], X[b[s:s + chunk]]
        out[s:s + chunk] = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    return out


def pair_cosine_dense(E: np.ndarray, a: np.ndarray, b: np.ndarray,
                      chunk: int = 5_000_000) -> np.ndarray:
    out = np.empty(len(a), dtype=np.float32)
    for s in range(0, len(a), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", E[a[s:s + chunk]], E[b[s:s + chunk]])
    return out
