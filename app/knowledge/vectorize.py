from __future__ import annotations

from collections.abc import Callable

from langchain_core.embeddings import Embeddings

from ..db.database import Database
from ..repositories import knowledge as repo
from .text import embedding_text
from .vector_store import VectorStore


def vectorize_pending(
    database: Database,
    store: VectorStore,
    embeddings: Embeddings,
    batch_size: int = 32,
    progress: Callable[[str], None] | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> int:
    """按主键顺序分批补齐 pending 知识块；重复 upsert 同一主键不会产生重复向量。"""

    total = 0
    after_id = 0
    while True:
        rows = repo.list_pending(database, after_id=after_id, limit=batch_size)
        if not rows:
            break
        original = getattr(store, "embedding_text_format", "standard") == "python-original"
        texts = [(f"{row.category}\n{row.questions}\n{row.answer}" if original
                  else embedding_text(row.category, row.questions, row.answer)) for row in rows]
        vectors = embeddings.embed_documents(texts)
        if len(vectors) != len(rows):
            raise RuntimeError("嵌入服务返回的向量数量与知识块数量不一致")
        ids = [row.id for row in rows]
        store.upsert_documents(ids, vectors, texts, [row.category for row in rows])
        repo.mark_vectorized(database, [(item_id, str(item_id)) for item_id in ids])
        after_id = ids[-1]
        total += len(ids)
        if on_batch is not None:
            on_batch(len(ids), total)
        if progress is not None:
            progress(f"向量化：本批 {len(ids)} 条，累计 {total} 条")
    return total
