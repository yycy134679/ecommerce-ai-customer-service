from __future__ import annotations

from langchain_core.embeddings import Embeddings

from ..db.database import Database
from ..repositories import knowledge as repo
from .errors import KnowledgeUnavailable
from .text import first_question
from .vector_store import VectorStore


class KnowledgeBase:
    """在线检索：向量库给 id 和相似度，MySQL 给原文。"""

    def __init__(
        self,
        database: Database,
        store: VectorStore,
        embeddings: Embeddings,
        top_k: int = 3,
        min_score: float = 0.55,
    ) -> None:
        self._database = database
        self._store = store
        self._embeddings = embeddings
        self._top_k = top_k
        self._min_score = min_score

    @property
    def min_score(self) -> float:
        return self._min_score

    @property
    def top_k(self) -> int:
        return self._top_k

    def search(self, keyword: str) -> list[dict[str, str]]:
        return [
            {
                "question": item["question"],
                "answer": item["answer"],
                "category": item["category"],
            }
            for item in self.search_with_scores(keyword)
            if item["eligible"]
        ]

    def search_with_scores(self, keyword: str) -> list[dict[str, object]]:
        """返回自测用的完整命中信息；低分项只展示，不供客服使用。"""

        try:
            vector = self._embeddings.embed_query(keyword)
            hits = self._store.search(vector, self._top_k)
        except KnowledgeUnavailable:
            raise
        except Exception as exc:
            raise KnowledgeUnavailable("嵌入服务或向量库暂时不可用") from exc

        ranked = [(int(item_id), float(score)) for item_id, score in hits]
        if not ranked:
            return []
        rows = repo.list_done_details_by_ids(
            self._database, [item_id for item_id, _ in ranked]
        )
        results: list[dict[str, object]] = []
        for item_id, score in ranked:
            row = rows.get(item_id)
            if row is None:
                continue
            results.append(
                {
                    "rank": len(results) + 1,
                    "id": row.id,
                    "score": round(score, 6),
                    "eligible": score >= self._min_score,
                    "question": first_question(row.questions),
                    "answer": row.answer,
                    "category": row.category,
                    "section_path": row.section_path,
                    "content_type": row.content_type,
                    "is_key_clause": row.is_key_clause,
                }
            )
        return results
