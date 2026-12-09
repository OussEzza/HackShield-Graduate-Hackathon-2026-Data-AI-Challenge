"""Hybrid Policy RAG: Okapi BM25 + TF-IDF Cosine + Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from vericlaim.schemas import PolicyClause

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class ClauseRetrievalScore:
    """Transparent per-clause retrieval scores from the hybrid RAG pipeline."""

    clause_id: str
    bm25_score: float
    tfidf_score: float
    rrf_score: float


class HybridPolicyRAG:
    """Combines lexical Okapi BM25 and bigram TF-IDF via Reciprocal Rank Fusion (RRF).

    Designed for small-to-medium policy corpora where zero-hallucination retrieval
    and deterministic CPU execution are required without heavy vector DB overhead.
    """

    def __init__(
        self,
        clauses: list[PolicyClause],
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> None:
        self._clauses = list(clauses)
        self._k1 = k1
        self._b = b
        self._rrf_k = rrf_k

        # TF-IDF index
        corpus = [f"{c.clause_id} {c.title} {c.text}" for c in self._clauses]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus) if corpus else None

        # Okapi BM25 index
        self._doc_tokens: list[list[str]] = [_tokenize(doc) for doc in corpus]
        self._doc_freqs: dict[str, int] = {}
        for tokens in self._doc_tokens:
            for tok in set(tokens):
                self._doc_freqs[tok] = self._doc_freqs.get(tok, 0) + 1
        total_len = sum(len(t) for t in self._doc_tokens)
        self._avg_dl = (total_len / len(self._doc_tokens)) if self._doc_tokens else 1.0

    def _score_bm25(self, query: str) -> list[float]:
        n_docs = len(self._doc_tokens)
        if n_docs == 0:
            return []
        q_tokens = _tokenize(query)
        scores: list[float] = []
        for tokens in self._doc_tokens:
            dl = len(tokens)
            tf_map: dict[str, int] = {}
            for tok in tokens:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            score = 0.0
            for q_tok in q_tokens:
                df = self._doc_freqs.get(q_tok, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = tf_map.get(q_tok, 0)
                if tf > 0:
                    denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / self._avg_dl))
                    score += idf * (tf * (self._k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def _score_tfidf(self, query: str) -> list[float]:
        if not self._clauses or self._tfidf_matrix is None or not query.strip():
            return [0.0 for _ in self._clauses]
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        return [float(s) for s in sims]

    def retrieve(self, query: str) -> dict[str, ClauseRetrievalScore]:
        """Score every policy clause using BM25, TF-IDF, and RRF fusion."""
        if not self._clauses:
            return {}

        bm25_raw = self._score_bm25(query)
        tfidf_raw = self._score_tfidf(query)

        bm25_order = sorted(range(len(self._clauses)), key=lambda idx: bm25_raw[idx], reverse=True)
        tfidf_order = sorted(
            range(len(self._clauses)), key=lambda idx: tfidf_raw[idx], reverse=True
        )

        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        tfidf_rank = {idx: rank for rank, idx in enumerate(tfidf_order, start=1)}

        results: dict[str, ClauseRetrievalScore] = {}
        for idx, clause in enumerate(self._clauses):
            rrf = (1.0 / (self._rrf_k + bm25_rank[idx])) + (1.0 / (self._rrf_k + tfidf_rank[idx]))
            results[clause.clause_id] = ClauseRetrievalScore(
                clause_id=clause.clause_id,
                bm25_score=round(bm25_raw[idx], 4),
                tfidf_score=round(tfidf_raw[idx], 4),
                rrf_score=round(rrf, 6),
            )
        return results
