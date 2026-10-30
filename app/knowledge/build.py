from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings

from ..config import load_settings
from ..db.database import Database
from ..model import build_embedding_model
from ..repositories import knowledge as repo
from .chunking import load_documents
from .vector_store import MilvusVectorStore, VectorStore
from .vectorize import vectorize_pending


DEFAULT_DOCS = Path("knowledge")


@dataclass(frozen=True)
class BuildReport:
    collection_created: bool
    reset: int
    created: int
    updated: int
    unchanged: int
    deleted: int
    vectorized: int


def build_knowledge(
    database: Database,
    docs_dir: Path,
    store: VectorStore,
    embeddings: Embeddings,
    batch_size: int = 32,
    progress=None,
) -> BuildReport:
    if batch_size <= 0:
        raise ValueError("批大小必须大于 0")

    collection_created = store.ensure_collection()
    reset = repo.reset_done_to_pending(database) if collection_created else 0
    if progress is not None and collection_created:
        progress(
            "Milvus 集合是新建的："
            f"已将 {reset} 条已向量化知识块回退为 pending"
        )

    drafts = load_documents(docs_dir)
    sync = repo.sync_document_chunks(database, drafts)
    if progress is not None:
        progress(
            f"同步 MySQL：新增 {len(sync.created)} 条，"
            f"更新 {sync.updated} 条，跳过 {sync.unchanged} 条，"
            f"删除 {len(sync.deleted)} 条"
        )

    store.delete(sync.deleted)
    vectorized = vectorize_pending(
        database,
        store,
        embeddings,
        batch_size=batch_size,
        progress=progress,
    )
    return BuildReport(
        collection_created=collection_created,
        reset=reset,
        created=len(sync.created),
        updated=sync.updated,
        unchanged=sync.unchanged,
        deleted=len(sync.deleted),
        vectorized=vectorized,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="把知识文档建入 MySQL 与 Milvus")
    parser.add_argument(
        "--docs",
        type=Path,
        default=DEFAULT_DOCS,
        help="知识文档目录，默认 knowledge",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="每批向量化的知识块数量"
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    database = Database(settings.database_url)
    store = MilvusVectorStore(settings.milvus_uri, settings.milvus_collection, hybrid=True,
                              embedding_text_format=settings.embedding_text_format)
    report = build_knowledge(
        database=database,
        docs_dir=args.docs,
        store=store,
        embeddings=build_embedding_model(settings),
        batch_size=args.batch_size,
        progress=print,
    )
    print(
        "建库完成："
        f"新增 {report.created} 条，更新 {report.updated} 条，"
        f"跳过 {report.unchanged} 条，删除 {report.deleted} 条，"
        f"本次向量化 {report.vectorized} 条"
    )


if __name__ == "__main__":
    main()
