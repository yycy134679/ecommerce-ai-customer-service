"""并发检索并保存结果；混合重排完成后通知生成队列。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from ..knowledge.retrieval import KnowledgeBase
from .data import STRATEGIES
from .engine import FixedEmbeddings, FixedUnderstanding
from .execution import EvaluationStopped, exception_details, model_step, progress_message, retry_step


def now():
    return datetime.now(timezone.utc).isoformat()


async def run(engine, storage, run_id, cases, run, cancelled, concurrency=10, on_retrieval=None):
    """并发跑完四策略召回并即时落盘；同一题的查询计划只算一次。"""
    concurrency = getattr(engine.settings, "rag_eval_concurrency", concurrency)
    existing = {(row["id"], row["strategy"]) for row in storage.retrievals(run_id)
                if row.get("status", "completed") == "completed"}
    failures = {(row["id"], row["strategy"]) for row in storage.retrievals(run_id)
                if row.get("status") == "failed"}
    todo = [case for case in cases if any((case["id"], strategy) not in existing for strategy in STRATEGIES)]
    semaphore = asyncio.Semaphore(concurrency)
    strategies = ("hybrid_rerank", *[s for s in STRATEGIES if s != "hybrid_rerank"]) if on_retrieval else STRATEGIES

    async def one(case):
        if cancelled(run_id):
            return 0
        async with semaphore:
            if cancelled(run_id):
                return 0
            plan_error = None
            try:
                plan = storage.get_plan(run_id, case["id"])
                if plan is None:
                    plan = await model_step(engine, lambda: engine.plan(case), lambda: cancelled(run_id))
                    storage.save_plan(run_id, case["id"], plan)
            except EvaluationStopped:
                return
            except Exception as exc:
                plan_error = exception_details(exc, engine.settings)
            for strategy in strategies:
                if cancelled(run_id):
                    break
                if (case["id"], strategy) in existing:
                    continue
                row = {"id": case["id"], "bucket": case["bucket"], "query": case["query"], "strategy": strategy}
                try:
                    if plan_error:
                        raise ValueError("查询计划失败：" + plan_error)
                    kb = KnowledgeBase(engine.database, engine.store, FixedEmbeddings(plan["vector"], plan.get("vectors")), top_k=50,
                                       strategy=strategy, understanding=FixedUnderstanding(plan), reranker=engine.reranker,
                                       guard=engine.guard, min_score=engine.settings.retrieval_min_score,
                                       rerank_min_score=engine.settings.rerank_min_score)
                    hits = await retry_step(
                        lambda: asyncio.to_thread(kb.search_with_scores, case["query"]),
                        lambda: cancelled(run_id),
                    )
                    row.update(status="completed", hits=hits[:10])
                except EvaluationStopped:
                    break
                except Exception as exc:
                    row.update(status="failed", hits=[], error=plan_error or exception_details(exc, engine.settings))
                storage.save_retrieval(run_id, row)
                key = (case["id"], strategy)
                if row["status"] == "completed":
                    existing.add(key)
                    failures.discard(key)
                else:
                    failures.add(key)
                run.update(retrieved=len(existing), completed=len(existing), retrieval_failed=len(failures),
                           failed=len(failures) + run.get("generation_failed", 0), updated_at=now())
                run["message"] = progress_message(run)
                storage.update_run(run)
                if strategy == "hybrid_rerank" and on_retrieval is not None:
                    on_retrieval(case)

    async with asyncio.TaskGroup() as group:
        for case in todo:
            group.create_task(one(case))
