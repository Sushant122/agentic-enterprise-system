"""Hybrid retrieval over the internal knowledge base (past-issue writeups,
resolution playbooks).

"Hybrid" here means combining two complementary signals rather than one
model class pretending to be both:

- BM25 (`rank_bm25`) is a sparse, exact-term-match ranker -- it's what
  finds a document because it literally contains "refund" when the query
  says "refund".
- TF-IDF cosine similarity acts as the softer, distribution-aware signal,
  rewarding documents whose overall term profile matches the query even
  without an exact phrase hit.

The two are combined with Reciprocal Rank Fusion (RRF) -- score(d) =
sum(1 / (k + rank_in_each_ranker(d))) -- rather than by averaging
min-max-normalized raw scores. RRF only looks at *rank position* in each
ranker, not the two rankers' raw score magnitudes, which matters here in
practice: on a small corpus, TF-IDF cosine similarities sit in a narrow
band (e.g. 0.03-0.16), and min-max-stretching that narrow band to [0, 1]
let noise in the weaker signal dominate the fused score and pull in the
wrong document. RRF is also what production hybrid-search systems
(Elasticsearch, Weaviate) use for exactly this reason when fusing a
sparse index with a dense one -- TF-IDF stands in for the dense side here
so the whole thing runs without a model download or GPU.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class RetrievedDocument:
    document: Document
    bm25_score: float
    tfidf_score: float
    hybrid_score: float


RRF_K = 60  # standard default from the original RRF paper; low sensitivity to exact value


def _rrf_scores(scores: list[float], k: int = RRF_K) -> list[float]:
    """Reciprocal Rank Fusion contribution for one ranker: 1/(k + rank),
    rank starting at 1 for the highest score. Documents with a score of
    exactly 0 (no match at all in this ranker) get no contribution."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    contributions = [0.0] * len(scores)
    for rank, idx in enumerate(order, start=1):
        if scores[idx] > 0:
            contributions[idx] = 1.0 / (k + rank)
    return contributions


class HybridIndex:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self._tokenized = [_tokenize(d.text) for d in documents]
        self._bm25 = BM25Okapi(self._tokenized) if documents else None

        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform([d.text for d in documents]) if documents else None

    @classmethod
    def from_directory(cls, directory: str | Path) -> "HybridIndex":
        directory = Path(directory)
        documents = []
        for path in sorted(directory.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
            documents.append(Document(doc_id=path.stem, title=title, text=text))
        return cls(documents)

    def search(self, query: str, top_k: int = 3, bm25_weight: float = 0.5) -> list[RetrievedDocument]:
        if not self.documents:
            return []

        bm25_scores = list(self._bm25.get_scores(_tokenize(query)))
        query_vec = self._vectorizer.transform([query])
        tfidf_scores = list(cosine_similarity(query_vec, self._tfidf_matrix)[0])

        bm25_rrf = _rrf_scores(bm25_scores)
        tfidf_rrf = _rrf_scores(tfidf_scores)

        results = []
        for doc, bm25_raw, tfidf_raw, bm25_r, tfidf_r in zip(
            self.documents, bm25_scores, tfidf_scores, bm25_rrf, tfidf_rrf
        ):
            hybrid = bm25_weight * bm25_r + (1 - bm25_weight) * tfidf_r
            results.append(RetrievedDocument(document=doc, bm25_score=round(bm25_raw, 3), tfidf_score=round(tfidf_raw, 3), hybrid_score=round(hybrid, 5)))

        results.sort(key=lambda r: r.hybrid_score, reverse=True)
        return [r for r in results[:top_k] if r.hybrid_score > 0]
