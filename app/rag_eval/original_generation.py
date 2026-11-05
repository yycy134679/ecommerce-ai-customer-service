"""原项目口径的生成段：四策略答案覆盖、混合重排忠实度、D 桶隔离知识出口图拒答。

答案先用原项目 ``RAG_ANSWER_PROMPT`` 生成；覆盖裁判和忠实度裁判只返回原项目
定义的字段。模型调用失败会重试一次，仍失败记 ``failed`` 并保留已完成的阶段，
不把缺失样本当成 0 分。
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from .execution import EvaluationStopped
from .original_caliber import (
    ABSENT_BUCKET, COVERAGE_PROMPT, FAITHFULNESS_PROMPT, GRADED_BUCKETS,
    RAG_ANSWER_PROMPT, STRATEGIES, CoverageJudgment, FaithfulnessJudgment,
    repair_hint, unsupported_models,
)
from .original_gate import build_knowledge_gate, evaluate_refusal_case
from .original_usage import add_call, message_usage

logger = logging.getLogger(__name__)


def _content(value: Any) -> str:
    content = getattr(value, "content", value)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def format_evidence(hits: list[dict]) -> str:
    """原项目 ``_format_evidence``：Top-K 证据带序号，问法:答案。"""
    return "\n".join(
        f"[{index + 1}] {hit.get('question', '')}:{hit.get('answer', '')}"
        for index, hit in enumerate(hits or [])
    )


async def _call(factory: Callable[[], Any], label: str, cancelled: Callable[[], bool],
                semaphore: asyncio.Semaphore, timeout: float, retry_delay: float):
    """带并发名额、超时和一次退避重试的模型调用；返回结果、错误和实际耗时。"""
    started_at = time.monotonic()
    for attempt in range(2):
        if cancelled():
            raise EvaluationStopped()
        try:
            async with semaphore:
                if cancelled():
                    raise EvaluationStopped()
                result = await asyncio.wait_for(factory(), timeout)
                return result, None, round(time.monotonic() - started_at, 3)
        except EvaluationStopped:
            raise
        except Exception as exc:
            error = f"{label}:{type(exc).__name__}"
            if attempt == 0:
                if retry_delay:
                    await asyncio.sleep(retry_delay)
                if cancelled():
                    raise EvaluationStopped()
                continue
            return None, error, round(time.monotonic() - started_at, 3)
    return None, f"{label}:unknown", round(time.monotonic() - started_at, 3)


def _judgment_dict(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}


def _as_judge(judge, schema):
    """允许调用方传裸聊天模型或已绑定的结构化 runnable。"""
    if hasattr(judge, "with_structured_output"):
        method = getattr(judge, "structured_method", None) or "function_calling"
        return judge.with_structured_output(schema, method=method, include_raw=True)
    return judge


def _parsed_with_raw(value):
    if isinstance(value, dict) and "parsed" in value:
        return value.get("parsed"), value.get("raw")
    return value, value


def _judgment_or_none(value, schema):
    """兼容裸结构化 runnable 返回 Pydantic 或普通 dict。"""
    if isinstance(value, schema):
        return value
    if isinstance(value, dict):
        try:
            return schema.model_validate(value)
        except Exception:
            return None
    return None


async def evaluate_generation_case(
    case: dict,
    strategy: str,
    hits: list[dict],
    *,
    answer_model,
    coverage_judge,
    faithfulness_judge,
    timeout: float = 45.0,
    retry_delay: float = 2.0,
    semaphore: asyncio.Semaphore | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    existing: dict | None = None,
    save: Callable[[dict], None] | None = None,
) -> dict:
    """生成并裁判一题一策略；已有答案或某一项裁判时只补缺的阶段。"""
    semaphore = semaphore or asyncio.Semaphore(1)
    coverage_judge = _as_judge(coverage_judge, CoverageJudgment)
    faithfulness_judge = _as_judge(faithfulness_judge, FaithfulnessJudgment)
    row = dict(existing or {})
    row.update({"id": case["id"], "bucket": case["bucket"], "query": case["query"],
                "strategy": strategy})
    row.setdefault("guard_hits", [])
    row.setdefault("metrics", {})
    points = case.get("expect_points") or [point["text"] for point in case.get("points", [])]
    evidence = format_evidence(hits)
    errors: list[str] = []
    started_at = time.monotonic()
    previous_duration = float(row.get("duration_seconds") or 0)

    def checkpoint() -> None:
        row["duration_seconds"] = round(previous_duration + (time.monotonic() - started_at), 3)
        if save is not None:
            save(row)

    if existing and existing.get("status") == "completed":
        return row

    if not row.get("answer"):
        answer, error, elapsed = await _call(
            lambda: (RAG_ANSWER_PROMPT | answer_model).ainvoke(
                {"query": case["query"], "evidence": evidence}
            ),
            f"answer:{strategy}:{case['id']}", cancelled, semaphore, timeout, retry_delay,
        )
        if answer is None:
            add_call(row, "answer", message_usage(None), elapsed)
            row.update(status="failed", stage="answer", error=error)
            checkpoint()
            return row
        add_call(row, "answer", message_usage(answer), elapsed)
        text = _content(answer)
        bad = unsupported_models(text, evidence)
        if bad:
            guard_hit = {"id": case["id"], "strategy": strategy, "models": bad, "fixed": False}
            row["guard_hits"].append(guard_hit)
            retry, retry_error, retry_elapsed = await _call(
                lambda: (RAG_ANSWER_PROMPT | answer_model).ainvoke(
                    {"query": case["query"],
                     "evidence": evidence + "\n\n" + repair_hint(bad)}
                ),
                f"guard:{strategy}:{case['id']}", cancelled, semaphore, timeout, retry_delay,
            )
            if retry is not None:
                add_call(row, "guard_rewrite", message_usage(retry), retry_elapsed)
                fixed_text = _content(retry)
                if not unsupported_models(fixed_text, evidence):
                    text = fixed_text
                    guard_hit["fixed"] = True
            elif retry_error:
                add_call(row, "guard_rewrite", message_usage(None), retry_elapsed)
                row["guard_error"] = retry_error
        row["answer"] = text
        row.update(status="generated", stage="judge")
        checkpoint()

    text = row["answer"]
    if points and row["metrics"].get("answer_coverage") is None:
        coverage, error, elapsed = await _call(
            lambda: (COVERAGE_PROMPT | coverage_judge).ainvoke(
                {"query": case["query"], "n": len(points),
                 "points": "\n".join(f"{index + 1}. {point}" for index, point in enumerate(points)),
                 "answer": text}
            ),
            f"coverage:{strategy}:{case['id']}", cancelled, semaphore, timeout, retry_delay,
        )
        if coverage is None:
            add_call(row, "coverage", message_usage(None), elapsed)
            errors.append(error or "coverage:unknown")
        else:
            coverage, coverage_raw = _parsed_with_raw(coverage)
            add_call(row, "coverage", message_usage(coverage_raw), elapsed)
            coverage = _judgment_or_none(coverage, CoverageJudgment)
            if coverage is None:
                errors.append("coverage:parse")
            else:
                count = max(0, min(int(coverage.covered_count), len(points)))
                row["metrics"]["answer_coverage"] = count / len(points)
                row["coverage_judgment"] = _judgment_dict(coverage)
        checkpoint()

    if strategy == "hybrid_rerank" and row["metrics"].get("faithfulness") is None:
        faithful, error, elapsed = await _call(
            lambda: (FAITHFULNESS_PROMPT | faithfulness_judge).ainvoke(
                {"evidence": evidence, "answer": text}
            ),
            f"faithfulness:{case['id']}", cancelled, semaphore, timeout, retry_delay,
        )
        if faithful is None:
            add_call(row, "faithfulness", message_usage(None), elapsed)
            errors.append(error or "faithfulness:unknown")
        else:
            faithful, faithful_raw = _parsed_with_raw(faithful)
            add_call(row, "faithfulness", message_usage(faithful_raw), elapsed)
            faithful = _judgment_or_none(faithful, FaithfulnessJudgment)
            if faithful is None:
                errors.append("faithfulness:parse")
            else:
                row["metrics"]["faithfulness"] = bool(faithful.faithful)
                row["faithfulness_judgment"] = _judgment_dict(faithful)
                if not faithful.faithful:
                    row["faith_detail"] = {
                        "id": case["id"], "bucket": case["bucket"], "query": case["query"],
                        "answer": text, "reason": faithful.reason,
                        "citations": [
                            {"n": index + 1, "chunk_id": hit.get("id"),
                             "section_path": hit.get("section_path", ""),
                             "question": hit.get("question", ""),
                             "answer": hit.get("answer", "")}
                            for index, hit in enumerate(hits or [])
                        ],
                    }
        checkpoint()

    required = []
    if points:
        required.append(row["metrics"].get("answer_coverage"))
    if strategy == "hybrid_rerank":
        required.append(row["metrics"].get("faithfulness"))
    complete = all(value is not None for value in required) if required else True
    row["status"] = "completed" if complete else "failed"
    row["stage"] = "done" if complete else "judge"
    if errors:
        row["error"] = "；".join(errors)
    else:
        row.pop("error", None)
    checkpoint()
    return row


def build_models(engine):
    """答案用当前聊天模型，裁判显式用温度 0；D 桶用隔离知识出口图。"""
    answer_model = engine.model
    settings = getattr(engine, "settings", None)
    judge_model = getattr(engine, "judge_model", None)
    if judge_model is None:
        if settings is not None and hasattr(settings, "model_copy"):
            from ..model import build_chat_model
            judge_model = build_chat_model(settings.model_copy(update={"llm_temperature": 0}))
        else:
            judge_model = answer_model
    method = getattr(settings, "structured_output_method", "function_calling")
    coverage_judge = judge_model.with_structured_output(CoverageJudgment, method=method, include_raw=True)
    faithfulness_judge = judge_model.with_structured_output(FaithfulnessJudgment, method=method, include_raw=True)
    return answer_model, coverage_judge, faithfulness_judge, build_knowledge_gate(engine)


async def run(engine, storage, run_id: str, cases: list[dict], run: dict,
              cancelled: Callable[[], bool], *, models=None,
              timeout: float = 45.0, retry_delay: float = 2.0):
    """并发跑四策略生成与 D 桶拒答；失败行保留阶段，续跑只补缺的部分。"""
    answer_model, coverage_judge, faithfulness_judge, gate_graph = models or build_models(engine)
    graded = [case for case in cases if case["bucket"] in GRADED_BUCKETS]
    absent = [case for case in cases if case["bucket"] == ABSENT_BUCKET and case["should_refuse"]]
    concurrency = getattr(getattr(engine, "settings", None), "rag_eval_concurrency", 10)
    semaphore = asyncio.Semaphore(concurrency)
    existing = {(row["id"], row["strategy"]): row for row in storage.results(run_id)}

    def save(row: dict) -> None:
        storage.save_result(run_id, row)

    tasks = []
    for strategy in STRATEGIES:
        for case in graded:
            previous = existing.get((case["id"], strategy))
            if previous and previous.get("status") == "completed":
                continue
            retrieval = storage.get_retrieval(run_id, case["id"], strategy)
            if retrieval is None or retrieval.get("status", "completed") != "completed":
                save({"id": case["id"], "bucket": case["bucket"], "query": case["query"],
                      "strategy": strategy, "status": "failed", "stage": "retrieval",
                      "error": "本题检索失败或未完成", "metrics": {}})
                continue
            task = asyncio.create_task(evaluate_generation_case(
                case, strategy, retrieval.get("hits") or [],
                answer_model=answer_model, coverage_judge=coverage_judge,
                faithfulness_judge=faithfulness_judge, timeout=timeout,
                retry_delay=retry_delay, semaphore=semaphore, cancelled=cancelled,
                existing=previous, save=save,
            ))
            tasks.append((case, strategy, task))

    for case in absent:
        previous = existing.get((case["id"], "online_refusal"))
        if previous and previous.get("status") == "completed":
            continue
        task = asyncio.create_task(evaluate_refusal_case(
            case, run_id=run_id, gate_graph=gate_graph, timeout=max(timeout, 180.0),
            retry_delay=retry_delay, semaphore=semaphore, cancelled=cancelled,
            existing=previous, save=save,
        ))
        tasks.append((case, "online_refusal", task))

    outcomes = await asyncio.gather(*(task for _, _, task in tasks), return_exceptions=True)
    stopped = False
    for (case, strategy, _), outcome in zip(tasks, outcomes):
        if isinstance(outcome, EvaluationStopped):
            stopped = True
            continue
        if not isinstance(outcome, BaseException):
            continue
        logger.error(
            "原口径评估任务异常：%s/%s", case["id"], strategy,
            exc_info=(type(outcome), outcome, outcome.__traceback__),
        )
        previous = storage.get_result(run_id, case["id"], strategy)
        row = dict(previous or {
            "id": case["id"], "bucket": case["bucket"], "query": case["query"],
            "strategy": strategy,
        })
        row.setdefault("metrics", {})
        row.update(status="failed", stage="task", error=f"task:{type(outcome).__name__}")
        storage.save_result(run_id, row)
    if stopped:
        raise EvaluationStopped()

    rows = storage.results(run_id)
    for row in rows:
        if row.get("status") in {"completed", "failed"}:
            continue
        if row.get("strategy") in STRATEGIES or row.get("strategy") == "online_refusal":
            row.update(status="failed", stage=row.get("stage") or "unknown",
                       error=row.get("error") or "调用未完成")
            storage.save_result(run_id, row)
    gen_rows = [row for row in rows if row.get("strategy") in STRATEGIES]
    refusal_rows = [row for row in rows if row.get("strategy") == "online_refusal"]
    run.update(
        generation_completed=sum(row.get("status") == "completed" for row in gen_rows),
        generation_failed=sum(row.get("status") == "failed" for row in gen_rows),
        refusal_completed=sum(row.get("status") == "completed" for row in refusal_rows),
        refusal_failed=sum(row.get("status") == "failed" for row in refusal_rows),
        message="生成段结束",
    )
    storage.update_run(run)
