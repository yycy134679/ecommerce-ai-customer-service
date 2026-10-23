"""检索段单独先跑：只做查询改写、嵌入与召回，不生成答案、不调裁判。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from ..knowledge.retrieval import KnowledgeBase
from .data import STRATEGIES
from .engine import FixedEmbeddings, FixedUnderstanding


def now():
    return datetime.now(timezone.utc).isoformat()


async def run(engine, storage, run_id, cases, run, cancelled, concurrency=6):
    """并发跑完四策略召回并即时落盘；同一题的查询计划只算一次。"""
    existing = {(row["id"], row["strategy"]) for row in storage.retrievals(run_id)}
    todo = [case for case in cases if any((case["id"], strategy) not in existing for strategy in STRATEGIES)]
    semaphore = asyncio.Semaphore(concurrency)

    async def one(case):
        if cancelled(run_id):
            return 0
        async with semaphore:
            if cancelled(run_id):
                return 0
            plan = storage.get_plan(run_id, case["id"])
            if plan is None:
                plan = await asyncio.wait_for(engine.plan(case), 120)
                storage.save_plan(run_id, case["id"], plan)
            done = 0
            for strategy in STRATEGIES:
                if cancelled(run_id):
                    break
                if (case["id"], strategy) in existing:
                    continue
                kb = KnowledgeBase(engine.database, engine.store, FixedEmbeddings(plan["vector"]), top_k=50,
                                   strategy=strategy, understanding=FixedUnderstanding(plan), reranker=engine.reranker,
                                   guard=engine.guard, min_score=engine.settings.retrieval_min_score,
                                   rerank_min_score=engine.settings.rerank_min_score)
                hits = await asyncio.to_thread(kb.search_with_scores, case["query"])
                storage.save_retrieval(run_id, {"id": case["id"], "bucket": case["bucket"], "query": case["query"],
                                                "strategy": strategy, "hits": hits[:10]})
                done += 1
            return done

    tasks = [asyncio.create_task(one(case)) for case in todo]
    finished = 0
    for task in asyncio.as_completed(tasks):
        finished += await task
        run.update(retrieved=len(existing) + finished, message=f"检索段 {len(existing) + finished}/{run['total']}",
                   updated_at=now())
        storage.save_run(run)
