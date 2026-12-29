import json
import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class KnowledgeDocument:
    doc_id: str
    title: str
    content: str
    source: str = "local"


@dataclass
class SearchHit:
    doc_id: str
    title: str
    content: str
    source: str
    bm25_score: float
    vector_score: float
    combined_score: float


class LocalKnowledgeEngine:
    """Persistent BM25 + optional local TF-IDF vector retrieval engine (100% offline)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, index_path: Optional[str | Path] = None):
        self.k1 = k1
        self.b = b
        self.documents: List[KnowledgeDocument] = []
        self._doc_tokens: List[List[str]] = []
        self._doc_freqs: Dict[str, int] = {}
        self._avgdl: float = 0.0
        self._vocab: Dict[str, int] = {}
        self._tfidf_matrix: Optional[np.ndarray] = None
        self.index_path = Path(index_path) if index_path else None
        if self.index_path and self.index_path.exists():
            self.load(self.index_path)

    def add_documents(self, docs: List[KnowledgeDocument], persist: bool = True) -> int:
        existing_ids = {d.doc_id for d in self.documents}
        added = 0
        for doc in docs:
            if doc.doc_id not in existing_ids:
                self.documents.append(doc)
                existing_ids.add(doc.doc_id)
                added += 1
        self._rebuild_index()
        if persist and self.index_path:
            self.save(self.index_path)
        return added

    def _rebuild_index(self) -> None:
        self._doc_tokens = [_tokenize(f"{d.title} {d.content}") for d in self.documents]
        n_docs = len(self.documents)
        if n_docs == 0:
            self._doc_freqs = {}
            self._avgdl = 0.0
            self._vocab = {}
            self._tfidf_matrix = None
            return

        self._avgdl = sum(len(t) for t in self._doc_tokens) / n_docs
        df: Dict[str, int] = {}
        for tokens in self._doc_tokens:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1
        self._doc_freqs = df
        self._vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}

        # Build L2-normalized TF-IDF matrix for optional local vector retrieval
        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for i, tokens in enumerate(self._doc_tokens):
            counts = Counter(tokens)
            for term, tf in counts.items():
                j = self._vocab[term]
                idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
                mat[i, j] = (1.0 + math.log(tf)) * idf
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._tfidf_matrix = mat / norms

    def _bm25_scores(self, query_tokens: List[str]) -> List[float]:
        n_docs = len(self.documents)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs
        scores = [0.0] * n_docs
        for i, tokens in enumerate(self._doc_tokens):
            dl = len(tokens)
            tf_map = Counter(tokens)
            s = 0.0
            for q in query_tokens:
                if q not in self._doc_freqs:
                    continue
                df = self._doc_freqs[q]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_map.get(q, 0)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self._avgdl)))
                    s += idf * (tf * (self.k1 + 1.0)) / denom
            scores[i] = s
        return scores

    def _vector_scores(self, query_tokens: List[str]) -> List[float]:
        n_docs = len(self.documents)
        if n_docs == 0 or self._tfidf_matrix is None or not query_tokens:
            return [0.0] * n_docs
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(query_tokens)
        for term, tf in counts.items():
            if term in self._vocab:
                j = self._vocab[term]
                idf = math.log((n_docs + 1.0) / (self._doc_freqs[term] + 1.0)) + 1.0
                q_vec[j] = (1.0 + math.log(tf)) * idf
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return [0.0] * n_docs
        q_vec /= norm
        sims = self._tfidf_matrix @ q_vec
        return [float(x) for x in sims]

    def search(self, query: str, top_k: int = 3, use_vector: bool = True) -> List[SearchHit]:
        if not self.documents or not query.strip():
            return []
        q_tokens = _tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        vec = self._vector_scores(q_tokens) if use_vector else [0.0] * len(self.documents)

        # Reciprocal Rank Fusion (RRF) + score normalization
        bm25_order = sorted(range(len(self.documents)), key=lambda i: bm25[i], reverse=True)
        vec_order = sorted(range(len(self.documents)), key=lambda i: vec[i], reverse=True)
        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}
        vec_rank = {idx: r + 1 for r, idx in enumerate(vec_order)}

        hits: List[SearchHit] = []
        for i, doc in enumerate(self.documents):
            if bm25[i] <= 0.0 and vec[i] <= 0.0:
                continue
            rrf = (1.0 / (60.0 + bm25_rank[i])) + (1.0 / (60.0 + vec_rank[i]) if use_vector else 0.0)
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    content=doc.content,
                    source=doc.source,
                    bm25_score=round(bm25[i], 4),
                    vector_score=round(vec[i], 4),
                    combined_score=round(rrf, 6),
                )
            )
        hits.sort(key=lambda h: h.combined_score, reverse=True)
        return hits[:top_k]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "documents": [asdict(d) for d in self.documents],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        payload = json.loads(p.read_text(encoding="utf-8"))
        self.k1 = float(payload.get("k1", 1.5))
        self.b = float(payload.get("b", 0.75))
        self.documents = [KnowledgeDocument(**d) for d in payload.get("documents", [])]
        self._rebuild_index()
