"""隔离知识快照与四策略检索所需的查询计划。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from sqlalchemy import select

from ..db.base import Base
from ..db.database import Database
from ..db.models import KnowledgeChunk
from ..knowledge.answering import EvidenceGuard
from ..knowledge.understanding import QueryUnderstanding
from ..knowledge.vector_store import MilvusVectorStore
from ..model import build_chat_model, build_embedding_model, build_reranker_model


class FixedUnderstanding:
    def __init__(self, plan: dict):
        self.plan = plan

    def rewrite(self, question: str):
        return self.plan["normalized"], self.plan["expanded"]

    def rewrite_with_plan(self, question: str):
        return self.plan["normalized"], self.plan["expanded"], None


class FixedEmbeddings:
    def __init__(self, vector, vectors=None):
        self.vector = vector
        self.vectors = vectors

    def embed_query(self, text):
        if self.vectors is None:
            return self.vector
        if text not in self.vectors:
            raise ValueError("查询片段缺少对应的评估向量")
        return self.vectors[text]


def knowledge_snapshot(database: Database) -> list[dict]:
    with database.session() as session:
        rows = session.scalars(select(KnowledgeChunk).order_by(KnowledgeChunk.id)).all()
        columns = ("id", "category", "questions", "answer", "content_hash", "section_path", "content_type", "is_key_clause", "vector_id", "vectorize_status")
        result = [{name: getattr(row, name) for name in columns} for row in rows]
    if not result or any(r["vectorize_status"] != "done" for r in result):
        raise ValueError("知识库为空或尚有待向量化知识块，请先完成建库")
    return result


class EvaluationEngine:
    def __init__(self, settings, root: Path, run: dict):
        self.settings, self.run = settings, run
        self.folder = root / run["id"]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.database = Database(f"sqlite+pysqlite:///{self.folder / 'sessions.sqlite'}")
        Base.metadata.create_all(self.database.engine)
        with self.database.session() as session:
            if not session.scalar(select(KnowledgeChunk.id).limit(1)):
                session.add_all(KnowledgeChunk(**r) for r in run["snapshot"]["knowledge"])
                session.commit()
        self.store = MilvusVectorStore(settings.milvus_uri, run["collection"], hybrid=True)
        self.model = build_chat_model(settings)
        self.embeddings = build_embedding_model(settings)
        self.reranker = build_reranker_model(settings)
        self.understanding = QueryUnderstanding(self.model, settings.structured_output_method)
        self.guard = EvidenceGuard(self.model, settings.structured_output_method)

    def prepare(self):
        # 拷贝现有向量，不重调嵌入；独立集合隔离后续知识编辑。
        if not self.store.ensure_collection():
            if self.store.count() == len(self.run["snapshot"]["knowledge"]):
                return
        source = MilvusVectorStore(self.settings.milvus_uri, self.run["snapshot"]["config"]["milvus_collection"], hybrid=True)
        ids = [r["id"] for r in self.run["snapshot"]["knowledge"]]
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            rows = source._get_client().query(source._collection, filter="id in " + json.dumps(batch),
                                             output_fields=["id", "vector", "text", "category"], timeout=30)
            if {int(r["id"]) for r in rows} != set(batch):
                raise ValueError("生产向量主键与知识快照不一致，未启动评估")
            self.store.upsert_documents([r["id"] for r in rows], [r["vector"] for r in rows],
                                        [r["text"] for r in rows], [r["category"] for r in rows])
        if self.store.count() != len(ids):
            raise ValueError("评估向量快照数量不一致")

    async def plan(self, case):
        from ..knowledge.retrieval import retrieval_clauses
        normalized, expanded = await self.understanding.arewrite(case["query"])
        queries = list(dict.fromkeys([normalized, *retrieval_clauses(case["query"], normalized)]))
        values = await asyncio.gather(*(asyncio.to_thread(self.embeddings.embed_query, query) for query in queries))
        vectors = dict(zip(queries, values))
        return {"normalized": normalized, "expanded": expanded, "vector": vectors[normalized], "vectors": vectors}
