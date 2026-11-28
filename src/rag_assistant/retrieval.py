"""Retrievers: BM25 (keyword), dense embeddings (semantic) and hybrid fusion.

BM25 is implemented from scratch with numpy so the project runs anywhere with
no model downloads. Dense retrieval uses sentence-transformers when installed;
hybrid mode merges both rankings with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = frozenset("""
a an and are as at be but by can do does for from has have how i if in into is it its
of on or our should so than that the their them then there these they this to was we
were what when where which while who why will with you your
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return [_stem(t) for t in tokens if t not in STOPWORDS]


def _stem(token: str) -> str:
    """Tiny suffix stripper: enough to match 'pipelines' with 'pipeline', 'retries' with 'retry'."""
    rules = (("ations", "ate"), ("ation", "ate"), ("ies", "y"), ("sses", "ss"), ("es", "e"), ("s", ""))
    for suffix, repl in rules:
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)] + repl
    return token


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(self.docs) else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        if not self.docs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg_len or 1))
        for term in set(q):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


class DenseRetriever:
    """Semantic search with sentence-transformers (optional dependency)."""

    def __init__(self, texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 embeddings: np.ndarray | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.embeddings = (
            embeddings if embeddings is not None
            else self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        )

    def search(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.embeddings @ q
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]


def reciprocal_rank_fusion(rankings: list[list[tuple[int, float]]], k: int = 60,
                           top_n: int = 4) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])[:top_n]
