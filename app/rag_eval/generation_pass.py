"""只评估混合重排；答案先落盘，裁判失败续跑不重复生成。"""
from __future__ import annotations

import asyncio

from ..knowledge.answering import answer_from_evidence, citation_sources, final_answer
from .judging import JudgeValidationError, judge
from .retrieval_pass import now
from .execution import EvaluationStopped, exception_details, model_step, progress_message, transient_error


async def generate(engine, query: str, hits: list[dict]) -> dict:
    sources = citation_sources(hits)
    result = await answer_from_evidence(engine.guard, query, sources)
    return {"answer": final_answer(result), "sources": sources,
            "refused": not result.sufficient, "reason": result.reason}


async def run(engine, storage, run_id, cases, run, cancelled, ready=None):
    existing = {r["id"]: r for r in storage.results(run_id) if r["strategy"] == "hybrid_rerank"}
    concurrency = engine.settings.rag_eval_concurrency
    queue = ready if ready is not None else asyncio.Queue()
    if ready is None:
        for case in cases:
            queue.put_nowait(case)
        for _ in range(concurrency):
            queue.put_nowait(None)

    def progress():
        rows = [r for r in storage.results(run_id) if r["strategy"] == "hybrid_rerank"]
        run.update(generated=sum("generation" in r for r in rows),
                   generation_completed=sum(r["status"] == "completed" for r in rows),
                   generation_failed=sum(r["status"] == "failed" for r in rows), updated_at=now())
        run["failed"] = run.get("retrieval_failed", 0) + run["generation_failed"]
        run["message"] = progress_message(run)
        storage.update_run(run)

    async def one(case):
        if cancelled(run_id) or existing.get(case["id"], {}).get("status") == "completed":
            return
        row = {"id": case["id"], "bucket": case["bucket"], "strategy": "hybrid_rerank",
               "status": "pending", "stage": "retrieval"}
        if "generation" in existing.get(case["id"], {}):
            row["generation"] = existing[case["id"]]["generation"]
        try:
            retrieval = storage.get_retrieval(run_id, case["id"], "hybrid_rerank")
            if retrieval is None or retrieval.get("status", "completed") != "completed":
                raise ValueError("本题混合重排检索失败")
            row["hits"] = retrieval["hits"]
            if "generation" not in row:
                row["stage"] = "generation"
                row["generation"] = await model_step(engine, lambda: generate(engine, case["query"], row["hits"]), lambda: cancelled(run_id))
                row.update(status="generated", stage="judge")
                storage.save_result(run_id, row)
                progress()
            if cancelled(run_id):
                return
            row["stage"] = "judge"
            judgment, metrics = await model_step(
                engine, lambda: judge(engine.model, engine.settings.structured_output_method, case, row["generation"]),
                lambda: cancelled(run_id),
                retryable=lambda exc: isinstance(exc, JudgeValidationError) or transient_error(exc))
            row.update(status="completed", judgment=judgment, metrics=metrics)
        except EvaluationStopped:
            return
        except Exception as exc:
            row.update(status="failed", error=f"{row['stage']}：{exception_details(exc, engine.settings)}")
        storage.save_result(run_id, row)
        progress()

    async def worker():
        while True:
            case = await queue.get()
            if case is None:
                return
            await one(case)

    async with asyncio.TaskGroup() as group:
        for _ in range(concurrency):
            group.create_task(worker())
    progress()
