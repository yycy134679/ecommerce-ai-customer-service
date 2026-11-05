from __future__ import annotations

import re

from langchain_core.embeddings import Embeddings

from ..db.database import Database
from ..repositories import knowledge as repo
from .errors import KnowledgeUnavailable
from .text import first_question
from .vector_store import VectorStore


_CLAUSE_SEPARATOR = re.compile(r"[,，;；?？。]")
_MIN_CLAUSE_LENGTH = 4


def relative_score_floor(best_score: float) -> float:
    return max(0.02, best_score * 0.1)


def split_clauses(query: str) -> list[str]:
    """把一问多意图的问题按标点拆成子句；拆不出两条就原样返回一条。"""
    parts = [
        part.strip()
        for part in _CLAUSE_SEPARATOR.split(query)
        if len(part.strip()) >= _MIN_CLAUSE_LENGTH
    ]
    return parts if len(parts) >= 2 else [query]


def retrieval_clauses(keyword: str, normalized: str) -> list[str]:
    """检索实际使用的子句：先拆改写句；改写句拆不开且与原句不同，再拆原句。"""
    clauses = split_clauses(normalized)
    if len(clauses) < 2 and normalized != keyword:
        clauses = split_clauses(keyword)
    return clauses


def _merge_round_robin(clause_results: list[list[dict[str, object]]]) -> list[dict[str, object]]:
    """各子句轮流出一条，按知识块去重；同一章节的后续知识块挪到末尾。"""
    merged: list[dict[str, object]] = []
    seen_ids: set[object] = set()
    seen_sections: set[object] = set()
    tail: list[dict[str, object]] = []
    for index in range(max((len(items) for items in clause_results), default=0)):
        for items in clause_results:
            if index >= len(items):
                continue
            item = items[index]
            key = item.get("id")
            if key is None:
                key = (item.get("section_path"), item.get("question"))
            if key in seen_ids:
                continue
            seen_ids.add(key)
            section = item.get("section_path") or ""
            if section in seen_sections:
                tail.append(item)
            else:
                seen_sections.add(section)
                merged.append(item)
    return [*merged, *tail]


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

    def _retrieve_clause(
        self, query: str, strategy: str, category: str | None, limit: int
    ) -> list[tuple[int, float]]:
        vector = [] if strategy == "bm25" else self._embeddings.embed_query(query)
        return self._store.retrieve(
            vector, query, strategy, limit=limit, category=category
        )

    def _rerank_hits(
        self, query: str, hits
    ) -> tuple[list[tuple[int, float]], dict[int, object]]:
        """按单条查询重排；只保留 MySQL 仍为 done 的知识块。"""
        ranked = [(int(item_id), float(score)) for item_id, score in hits]
        rows = repo.list_done_details_by_ids(
            self._database, [item_id for item_id, _ in ranked]
        )
        candidates = [(item_id, score) for item_id, score in ranked if item_id in rows]
        if not candidates:
            return [], rows
        if self.reranker is None:
            raise RuntimeError("尚未配置重排模型")
        documents = [
            f"{first_question(rows[item_id].questions)}\n{rows[item_id].answer}"
            for item_id, _ in candidates
        ]
        order = self.reranker.rank(query, documents)
        ranked = [(candidates[index][0], float(score)) for index, score in order]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked, rows

    def _item(
        self, row, score: float, eligible: bool, rank: int
    ) -> dict[str, object]:
        return {
            "rank": rank,
            "id": row.id,
            "score": round(score, 6),
            "eligible": eligible,
            "question": first_question(row.questions),
            "answer": row.answer,
            "category": row.category,
            "section_path": row.section_path,
            "content_type": row.content_type,
            "is_key_clause": row.is_key_clause,
        }

    def _assemble(
        self,
        ranked: list[tuple[int, float]],
        rows: dict[int, object],
        strategy: str,
        *,
        best: float | None = None,
        floor: float | None = None,
    ) -> list[dict[str, object]]:
        """按策略口径生成结果行；重排资格由调用方在全量合并后统一计算。"""
        results: list[dict[str, object]] = []
        for item_id, score in ranked:
            row = rows.get(item_id)
            if row is None:
                continue
            if strategy == "hybrid_rerank":
                eligible = (
                    best is not None
                    and best >= self.rerank_min_score
                    and score >= (floor or 0)
                )
            elif strategy == "dense":
                eligible = score >= self._min_score
            else:
                eligible = score > 0
            results.append(self._item(row, score, eligible, len(results) + 1))
        return results

    def _limit(self, strategy: str) -> int:
        return self._rerank_top_k if strategy == "hybrid_rerank" else self._top_k

    def _clause_diagnostics(
        self, clauses: list[str], per_clause: list[list[tuple[int, float]]], strategy: str
    ) -> list[dict[str, object]]:
        """逐子句保留最高分和该子句是否达到自己的门槛，供部分证据判断。"""
        items: list[dict[str, object]] = []
        for clause, ranked in zip(clauses, per_clause):
            best = max((float(score) for _, score in ranked), default=None)
            if strategy == "hybrid_rerank":
                eligible = best is not None and best >= self.rerank_min_score
            elif strategy == "dense":
                eligible = best is not None and best >= self._min_score
            else:
                eligible = best is not None and best > 0
            items.append({
                "query": clause,
                "best_score": round(best, 6) if best is not None else None,
                "eligible": eligible,
            })
        return items

    def _search_clauses(
        self,
        keyword: str,
        normalized: str,
        expanded: str,
        clauses: list[str],
        category: str | None,
        strategy: str,
        plan,
    ) -> dict:
        """每个子句各检索一遍，再轮转合并；diagnostics.clauses 记录每条子句的最高分和门槛。"""
        per_clause: list[list[tuple[int, float]]] = []
        rows: dict[int, object] = {}
        for clause in clauses:
            limit = 50 if strategy in {"hybrid", "hybrid_rerank"} else self._top_k
            hits = self._retrieve_clause(clause, strategy, category, limit)
            if strategy == "hybrid_rerank":
                try:
                    ranked, clause_rows = self._rerank_hits(clause, hits)
                except KnowledgeUnavailable:
                    raise
                except Exception as exc:
                    raise KnowledgeUnavailable("重排服务暂时不可用") from exc
                rows.update(clause_rows)
                per_clause.append(ranked[: self._rerank_top_k])
            else:
                per_clause.append(
                    [(int(item_id), float(score)) for item_id, score in hits]
                )
        if strategy != "hybrid_rerank":
            ids = [item_id for ranked in per_clause for item_id, _ in ranked]
            rows = repo.list_done_details_by_ids(self._database, ids)

        merged = _merge_round_robin(
            [self._assemble(ranked, rows, strategy) for ranked in per_clause]
        )
        diagnostics = {
            "original_query": keyword,
            "normalized_query": normalized,
            "expanded_query": expanded,
            "rerank_query": "\n".join(clauses) if strategy == "hybrid_rerank" else None,
            "rerank_queries": clauses if strategy == "hybrid_rerank" else None,
            "clauses": self._clause_diagnostics(clauses, per_clause, strategy),
            "out_of_scope": bool(getattr(plan, "out_of_scope", False)),
            "scope_reason": getattr(plan, "scope_reason", "") or None,
            "best_score": None,
            "batch_min_score": self.rerank_min_score
            if strategy == "hybrid_rerank"
            else None,
            "batch_eligible": None,
            "candidate_min_score": None,
        }
        if strategy == "hybrid_rerank" and merged:
            best = max(float(item["score"]) for item in merged)
            floor = relative_score_floor(best)
            diagnostics.update(
                best_score=best,
                batch_min_score=self.rerank_min_score,
                batch_eligible=best >= self.rerank_min_score,
                candidate_min_score=floor,
            )
            for item in merged:
                item["eligible"] = (
                    best >= self.rerank_min_score
                    and float(item["score"]) >= floor
                )
        results = [
            {**item, "rank": index}
            for index, item in enumerate(merged[: self._limit(strategy)], 1)
        ]
        return {"results": results, "diagnostics": diagnostics}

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
            clauses = retrieval_clauses(keyword, normalized)
            if len(clauses) >= 2:
                return self._search_clauses(
                    keyword, normalized, expanded, clauses, category, strategy, plan
                )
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
            "rerank_queries": [keyword] if strategy == "hybrid_rerank" else None,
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
        """逐查询召回并各自重排，按知识块最高重排分合并；不再调用查询理解。

        diagnostics.rerank_queries 是实际参与重排的全部查询；diagnostics.rerank_query
        保留旧页面和调用方的兼容值，不代表完整重排列表。
        """
        strategy = self.strategy
        if strategy not in {"dense", "bm25", "hybrid", "hybrid_rerank"}:
            raise ValueError("未知检索策略")
        all_queries = list(dict.fromkeys([keyword, *queries]))
        rows: dict[int, object] = {}
        try:
            if strategy == "hybrid_rerank":
                best: dict[int, tuple[int, float]] = {}
                for query in all_queries:
                    hits = self._retrieve_clause(query, strategy, category, 50)
                    try:
                        ranked, query_rows = self._rerank_hits(query, hits)
                    except KnowledgeUnavailable:
                        raise
                    except Exception as exc:
                        raise KnowledgeUnavailable("重排服务暂时不可用") from exc
                    rows.update(query_rows)
                    for rank, (item_id, score) in enumerate(
                        ranked[: self._rerank_top_k], 1
                    ):
                        previous = best.get(item_id)
                        if (
                            previous is None
                            or score > previous[1]
                            or (score == previous[1] and rank < previous[0])
                        ):
                            best[item_id] = (rank, score)
                hits = [
                    (item_id, pair[1])
                    for item_id, pair in sorted(
                        best.items(), key=lambda item: (-item[1][1], item[1][0])
                    )
                ]
            else:
                best_rank: dict[int, tuple[int, float]] = {}
                for query in all_queries:
                    hits = self._retrieve_clause(query, strategy, category, 50)
                    for rank, (item_id, score) in enumerate(hits, 1):
                        item_id, score = int(item_id), float(score)
                        previous = best_rank.get(item_id)
                        if previous is None or rank < previous[0] or (
                            rank == previous[0] and score > previous[1]
                        ):
                            best_rank[item_id] = (rank, score)
                hits = [
                    (item_id, pair[1])
                    for item_id, pair in sorted(
                        best_rank.items(), key=lambda item: item[1][0]
                    )
                ]
                rows = repo.list_done_details_by_ids(
                    self._database, [item_id for item_id, _ in hits]
                )
        except KnowledgeUnavailable:
            raise
        except Exception as exc:
            raise KnowledgeUnavailable("多查询嵌入服务或检索库暂时不可用") from exc
        # 兼容现有诊断与页面：rerank_query 保留旧显示值；实际列表见 rerank_queries。
        rerank_query = f"{keyword}\n{queries[0]}" if queries else keyword
        diagnostics = {
            "original_query": keyword, "normalized_query": keyword,
            "expanded_query": "\n".join(all_queries),
            "rerank_query": rerank_query if strategy == "hybrid_rerank" else None,
            "rerank_queries": all_queries if strategy == "hybrid_rerank" else None,
            "out_of_scope": False, "scope_reason": None, "best_score": None,
            "batch_min_score": self.rerank_min_score if strategy == "hybrid_rerank" else None,
            "batch_eligible": None, "candidate_min_score": None,
        }
        if strategy == "hybrid_rerank" and hits:
            best_score = max(score for _, score in hits)
            floor = relative_score_floor(best_score)
            diagnostics.update(
                best_score=best_score,
                batch_min_score=self.rerank_min_score,
                batch_eligible=best_score >= self.rerank_min_score,
                candidate_min_score=floor,
            )
            results = self._assemble(
                hits, rows, strategy, best=best_score, floor=floor
            )
        else:
            results = self._assemble(hits, rows, strategy)
        return {
            "results": results[: self._limit(strategy)],
            "diagnostics": diagnostics,
        }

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
                relative_floor = relative_score_floor(best)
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
