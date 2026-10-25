from __future__ import annotations

from langchain_core.embeddings import Embeddings

from ..db.database import Database
from ..repositories import knowledge as repo
from .errors import KnowledgeUnavailable
from .text import first_question
from .vector_store import VectorStore


class KnowledgeBase:
    """在线检索统一查询理解、召回和重排，MySQL 提供引用原文。"""

    def __init__(
        self,
        database: Database,
        store: VectorStore,
        embeddings: Embeddings,
        top_k: int = 3,
        min_score: float = 0.55,
        strategy: str = "dense",
        reranker=None,
        understanding=None,
        guard=None,
        rerank_min_score: float = 0.05,
        rerank_top_k: int = 10,
    ) -> None:
        self.strategy = strategy
        self.reranker = reranker
        self.understanding = understanding
        self.guard = guard
        self.rerank_min_score = rerank_min_score
        self._rerank_top_k = rerank_top_k
        self._database = database
        self._store = store
        self._embeddings = embeddings
        self._top_k = top_k
        self._min_score = min_score

    @property
    def min_score(self) -> float | None:
        if self.strategy == "hybrid_rerank":
            return self.rerank_min_score
        return self._min_score if self.strategy == "dense" else None

    @property
    def score_type(self) -> str:
        return {"dense": "COSINE", "bm25": "BM25", "hybrid": "RRF", "hybrid_rerank": "Rerank"}[self.strategy]

    @property
    def top_k(self) -> int:
        return self._rerank_top_k if self.strategy == "hybrid_rerank" else self._top_k

    def search(self, keyword: str, category: str | None = None) -> list[dict[str, object]]:
        results = [item for item in self.search_with_scores(keyword, category=category) if item["eligible"]]
        if self.strategy == "dense" and self.guard is None:
            return [{key: item[key] for key in ("question", "answer", "category")} for item in results]
        return results

    def search_with_scores(self, keyword: str, category: str | None = None, strategy: str | None = None) -> list[dict[str, object]]:
        """在线与评估共用检索路径；策略可由评估命令指定。"""
        return self.search_with_diagnostics(keyword, category, strategy)["results"]

    def search_with_diagnostics(self, keyword: str, category: str | None = None, strategy: str | None = None) -> dict:
        """诊断与结果属于同一次请求，不在知识库实例中保存查询状态。"""
        strategy = strategy or self.strategy
        if strategy not in {"dense", "bm25", "hybrid", "hybrid_rerank"}:
            raise ValueError("未知检索策略")
        try:
            if self.understanding:
                normalized, expanded, plan = self.understanding.rewrite_with_plan(keyword)
            else:
                normalized, expanded, plan = keyword, keyword, None
            vector = [] if strategy == "bm25" else self._embeddings.embed_query(normalized)
            if strategy == "dense" and category is None and self.strategy == "dense":
                hits = self._store.search(vector, self._top_k)
            else:
                hits = self._store.retrieve(vector, expanded, strategy, limit=50, category=category)
        except KnowledgeUnavailable:
            raise
        except Exception as exc:
            raise KnowledgeUnavailable("查询理解、嵌入服务或检索库暂时不可用") from exc

        diagnostics = {
            "original_query": keyword,
            "normalized_query": normalized,
            "expanded_query": expanded,
            "rerank_query": keyword if strategy == "hybrid_rerank" else None,
            "out_of_scope": bool(getattr(plan, "out_of_scope", False)),
            "scope_reason": getattr(plan, "scope_reason", "") or None,
            "best_score": None,
            "batch_min_score": self.rerank_min_score if strategy == "hybrid_rerank" else None,
            "batch_eligible": None,
            "candidate_min_score": None,
        }
        return self._rank_results(keyword, hits, strategy, diagnostics)

    def search_multi_with_diagnostics(
        self, keyword: str, queries: list[str], category: str | None = None,
    ) -> dict:
        """逐查询召回、按最佳排名合并、统一重排；不再调用查询理解。"""
        strategy = self.strategy
        if strategy not in {"dense", "bm25", "hybrid", "hybrid_rerank"}:
            raise ValueError("未知检索策略")
        best: dict[int, tuple[int, float]] = {}
        all_queries = list(dict.fromkeys([keyword, *queries]))
        try:
            for query in all_queries:
                vector = [] if strategy == "bm25" else self._embeddings.embed_query(query)
                hits = self._store.retrieve(vector, query, strategy, limit=50, category=category)
                for rank, (item_id, score) in enumerate(hits, 1):
                    item_id, score = int(item_id), float(score)
                    previous = best.get(item_id)
                    if previous is None or rank < previous[0] or (rank == previous[0] and score > previous[1]):
                        best[item_id] = (rank, score)
        except KnowledgeUnavailable:
            raise
        except Exception as exc:
            raise KnowledgeUnavailable("多查询嵌入服务或检索库暂时不可用") from exc
        hits = [(item_id, pair[1]) for item_id, pair in sorted(best.items(), key=lambda item: item[1][0])]
        diagnostics = {
            "original_query": keyword, "normalized_query": keyword,
            "expanded_query": "\n".join(all_queries),
            "rerank_query": keyword if strategy == "hybrid_rerank" else None,
            "out_of_scope": False, "scope_reason": None, "best_score": None,
            "batch_min_score": self.rerank_min_score if strategy == "hybrid_rerank" else None,
            "batch_eligible": None, "candidate_min_score": None,
        }
        return self._rank_results(keyword, hits, strategy, diagnostics)

    def _rank_results(self, keyword: str, hits, strategy: str, diagnostics: dict) -> dict:
        """单查询与多查询共用原文读取、重排、分数门槛和返回结构。"""
        ranked = [(int(item_id), float(score)) for item_id, score in hits]
        if not ranked:
            return {"results": [], "diagnostics": diagnostics}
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
                    "eligible": score >= self._min_score if strategy == "dense" else score > 0,
                    "question": first_question(row.questions),
                    "answer": row.answer,
                    "category": row.category,
                    "section_path": row.section_path,
                    "content_type": row.content_type,
                    "is_key_clause": row.is_key_clause,
                }
            )
        if strategy == "hybrid_rerank" and results:
            try:
                if self.reranker is None:
                    raise RuntimeError("尚未配置重排模型")
                ranked = self.reranker.rank(keyword, [f"{r['question']}\n{r['answer']}" for r in results])
                best = max((score for _, score in ranked), default=0)
                relative_floor = max(0.02, best * 0.1)
                diagnostics.update(best_score=best, batch_min_score=self.rerank_min_score,
                                   batch_eligible=best >= self.rerank_min_score,
                                   candidate_min_score=relative_floor)
                results = [{**results[i], "score": score,
                            "eligible": best >= self.rerank_min_score and score >= relative_floor,
                            "rank": n} for n, (i, score) in enumerate(ranked, 1)]
            except Exception as exc:
                raise KnowledgeUnavailable("重排服务暂时不可用") from exc
        limit = self._rerank_top_k if strategy == "hybrid_rerank" else self._top_k
        return {"results": results[:limit],
                "diagnostics": diagnostics}
