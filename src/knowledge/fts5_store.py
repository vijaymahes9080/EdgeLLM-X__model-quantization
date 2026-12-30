"""Flash-backed SQLite FTS5 BM25 knowledge store for low-RAM (<50 MB) edge devices."""

from __future__ import annotations

from collections import Counter
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Sequence


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class FlashFTS5KnowledgeStore:
    """Persistent SQLite FTS5 BM25 store using WAL mode and external-content tables."""

    def __init__(self, db_path: str | Path, cache_size_kb: int = 8000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas(cache_size_kb)
        self._init_schema()

    def _configure_pragmas(self, cache_size_kb: int) -> None:
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.execute(f"PRAGMA cache_size = -{abs(int(cache_size_kb))};")
        self._conn.execute("PRAGMA temp_store = FILE;")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                title TEXT DEFAULT '',
                content TEXT NOT NULL,
                metadata_json TEXT DEFAULT '{}'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                title,
                content,
                content='chunks',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, title, content)
                VALUES (new.id, new.title, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, title, content)
                VALUES ('delete', old.id, old.title, old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, title, content)
                VALUES ('delete', old.id, old.title, old.content);
                INSERT INTO chunks_fts(rowid, title, content)
                VALUES (new.id, new.title, new.content);
            END;
            """
        )
        self._conn.commit()

    def add_chunks(self, items: Sequence[dict[str, Any]]) -> int:
        """Insert a batch of chunks into flash-backed SQLite FTS5."""
        if not items:
            return 0
        rows = [
            (
                str(item.get("doc_id", f"doc_{idx}")),
                str(item.get("title", "")),
                str(item["content"]),
                json.dumps(item.get("metadata", {})),
            )
            for idx, item in enumerate(items)
        ]
        with self._conn:
            self._conn.executemany(
                "INSERT INTO chunks (doc_id, title, content, metadata_json) VALUES (?, ?, ?, ?);",
                rows,
            )
        return len(rows)

    @staticmethod
    def _sanitize_fts_query(query: str) -> str:
        tokens = _TOKEN_RE.findall(query)
        if not tokens:
            return ""
        return " OR ".join(f'"{tok}"' for tok in tokens)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Query the FTS5 BM25 index without loading the corpus into RAM."""
        fts_query = self._sanitize_fts_query(query)
        if not fts_query or top_k <= 0:
            return []

        cursor = self._conn.execute(
            """
            SELECT
                c.id,
                c.doc_id,
                c.title,
                c.content,
                c.metadata_json,
                -bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?;
            """,
            (fts_query, int(top_k)),
        )
        results: list[dict[str, Any]] = []
        for row in cursor.fetchall():
            results.append(
                {
                    "id": row["id"],
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata_json"] or "{}"),
                    "score": float(row["score"]),
                }
            )
        return results

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks;").fetchone()
        return int(row["cnt"]) if row else 0

    @staticmethod
    def _char_ngrams_and_tokens(text: str) -> Counter[str]:
        lower = text.lower()
        tokens = _TOKEN_RE.findall(lower)
        counts: Counter[str] = Counter(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    counts[tok[i : i + 3]] += 1
        return counts

    @staticmethod
    def _cosine_sim(a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b.get(k, 0) for k, val in a.items())
        if dot == 0:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        return dot / (norm_a * norm_b) if (norm_a > 0 and norm_b > 0) else 0.0

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Lightweight local vector/semantic scoring using token + char-3gram cosine."""
        if not query.strip() or top_k <= 0:
            return []
        q_vec = self._char_ngrams_and_tokens(query)
        if not q_vec:
            return []
        cursor = self._conn.execute("SELECT id, doc_id, title, content, metadata_json FROM chunks;")
        scored: list[tuple[float, sqlite3.Row]] = []
        for row in cursor.fetchall():
            sim = self._cosine_sim(q_vec, self._char_ngrams_and_tokens(f"{row['title']} {row['content']}"))
            if sim > 0.0:
                scored.append((sim, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": row["id"],
                "doc_id": row["doc_id"],
                "title": row["title"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "score": float(sim),
            }
            for sim, row in scored[: int(top_k)]
        ]

    def hybrid_search_rrf(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
        candidate_pool: int = 20,
    ) -> list[dict[str, Any]]:
        """Offline Micro-Hybrid RAG combining FTS5 BM25 + local semantic cosine via RRF (1 / (60 + rank))."""
        if top_k <= 0 or not query.strip():
            return []
        pool = max(int(top_k), int(candidate_pool))
        bm25_hits = self.search(query, top_k=pool)
        sem_hits = self.semantic_search(query, top_k=pool)

        rrf_scores: dict[int, float] = {}
        by_id: dict[int, dict[str, Any]] = {}
        for rank, item in enumerate(bm25_hits, start=1):
            cid = int(item["id"])
            by_id[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, item in enumerate(sem_hits, start=1):
            cid = int(item["id"])
            by_id.setdefault(cid, item)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[: int(top_k)]
        results: list[dict[str, Any]] = []
        for cid in ranked_ids:
            entry = dict(by_id[cid])
            entry["rrf_score"] = float(rrf_scores[cid])
            results.append(entry)
        return results

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "FlashFTS5KnowledgeStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
