"""Flash-backed SQLite FTS5 BM25 knowledge store for low-RAM (<50 MB) edge devices."""

from __future__ import annotations

import json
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

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "FlashFTS5KnowledgeStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
