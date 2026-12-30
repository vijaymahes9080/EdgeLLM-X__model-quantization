"""Flash-backed offline knowledge indexing (SQLite FTS5 BM25)."""

from src.knowledge.fts5_store import FlashFTS5KnowledgeStore

__all__ = ["FlashFTS5KnowledgeStore"]
