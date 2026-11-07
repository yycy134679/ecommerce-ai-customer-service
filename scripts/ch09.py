"""第九章批处理入口：只通过显式命令运行付费作业。"""

import argparse
import asyncio
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from sqlalchemy import select

from app.config import load_settings
from app.db.database import Database
from app.db.models import EvalRun
from app.flywheel.confidence import calibrate, compute_evidence_confidence
from app.flywheel.service import job_lock, process_pending, refresh_suggestions


def report(settings, name, data):
    root = settings.flywheel_dir / "reports"
    root.mkdir(parents=True, exist_ok=True)
    data["generated_at"] = datetime.now(UTC).isoformat()
    rendered = json.dumps(data, ensure_ascii=False, indent=2)
    temp = root / f"{name}.json.tmp"
    temp.write_text(rendered)
    temp.replace(root / f"{name}.json")
    (root / f"{name}.txt").write_text(rendered)
    print(rendered, flush=True)


def cost(settings, days):
    if not all(
        (
            settings.langfuse_base_url,
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
        )
    ):
        raise ValueError("请先配置并启动 Langfuse")
    groups = defaultdict(
        lambda: {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "missing_usage": 0,
        }
    )
    since = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    with httpx.Client(
        base_url=settings.langfuse_base_url.rstrip("/"),
        auth=(
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
        ),
        timeout=30,
    ) as client:
        page = 1
        while True:
            response = client.get(
                "/api/public/traces",
                params={"page": page, "limit": 100, "fromTimestamp": since},
            )
            response.raise_for_status()
            payload = response.json()
            for trace in payload["data"]:
                detail = client.get(f"/api/public/traces/{trace['id']}")
                detail.raise_for_status()
                value = detail.json()
                metadata = value.get("metadata") or {}
                if metadata.get("workload") != "chat":
                    continue
                intent = metadata.get("intent") or next(
                    (x[7:] for x in value.get("tags", []) if x.startswith("intent:")),
                    "未识别",
                )
                bucket = groups[intent]
                bucket["requests"] += 1
                for obs in value.get("observations", []):
                    if str(obs.get("type", "")).upper() != "GENERATION":
                        continue
                    usage = obs.get("usageDetails") or obs.get("usage") or {}
                    if not usage:
                        bucket["missing_usage"] += 1
                    incoming = usage.get("input", usage.get("promptTokens", 0)) or 0
                    outgoing = (
                        usage.get("output", usage.get("completionTokens", 0)) or 0
                    )
                    bucket["input_tokens"] += incoming
                    bucket["output_tokens"] += outgoing
                    bucket["total_tokens"] += (
                        usage.get(
                            "total", usage.get("totalTokens", incoming + outgoing)
                        )
                        or 0
                    )
            if page >= payload.get("meta", {}).get("totalPages", 1):
                break
            page += 1
    total = sum(x["total_tokens"] for x in groups.values())
    rows = [
        dict(
            intent=k,
            **v,
            average_tokens=v["total_tokens"] / v["requests"],
            share=v["total_tokens"] / total if total else 0,
        )
        for k, v in groups.items()
    ]
    report(
        settings,
        "cost_by_intent",
        {
            "days": days,
            "rows": sorted(rows, key=lambda x: x["total_tokens"], reverse=True),
        },
    )


def verified_calibration_cases(cases, review_path=Path("evaluations/original/calibration-review.json")):
    """原项目题集只采信复核文件中标为 verified 的题目；冲突题和待复核题不参与阈值计算。

    verified 只表示已对照当前知识库复核，可能来自模型复核，不等于人工逐题确认。
    """
    if not any(case.get("dataset_version") in {"python-original-20261029", "mewhelp-shipping-20261029", "mewhelp-20261107"} for case in cases):
        return cases
    if not review_path.exists():
        raise ValueError("原项目题集尚无阈值复核标注；请先建立 evaluations/original/calibration-review.json")
    reviews = json.loads(review_path.read_text(encoding="utf-8"))
    if not isinstance(reviews, dict):
        raise ValueError("阈值标注必须是以题号为键的对象")
    selected = []
    for case in cases:
        review = reviews.get(case['id'])
        if not isinstance(review, dict) or review.get('status') != 'verified':
            continue
        label = review.get('should_refuse')
        if not isinstance(label, bool) or label != bool(case['should_refuse']):
            raise ValueError(f"题目 {case['id']} 的复核标注与原题不一致")
        selected.append(case)
    if not any(item['should_refuse'] for item in selected) or not any(not item['should_refuse'] for item in selected):
        raise ValueError("verified 的阈值标注须同时包含可答题和应拒答题")
    return selected


# 校准必须复现线上证据闸的输入：先经意图分类决定出口，知识出口走单查询检索，
# 退款售后出口走扩写后的多查询检索；只在原话上做单查询会得到另一组候选与分数。
CALIBRATION_PATH_VERSION = "online-route-v1"
# 只有这两个出口经过证据闸；其他出口的题阈值管不到，计入校准只会稀释误放率。
GATED_ROUTES = ("知识类", "退款售后")


def online_workflow(app, settings):
    from app.agent.workflow import WorkflowNodes

    return WorkflowNodes(
        model=app.state.chat_model,
        settings=settings,
        intent_model=app.state.intent_model,
        registry=app.state.tool_registry,
        knowledge=app.state.knowledge,
        database=app.state.database,
        structured_output_method=settings.structured_output_method,
        retrieval_timeout_seconds=settings.retrieval_timeout_seconds,
    )


def calibration_state(case):
    from langchain_core.messages import HumanMessage

    from app.agent.state import reset_turn_fields

    return {
        **reset_turn_fields(),
        "messages": [HumanMessage(content=case["query"])],
        "conversation_id": f"calibration:{case['id']}",
        "customer_id": "calibration",
        "user_message": case["query"],
        "resolved_query": case["query"],
        "summary": None,
        "summary_upto_msg_id": None,
        "layer1_from_msg_id": None,
        "ticket_requested": False,
        "about_specific_order": False,
    }


async def online_sample(workflow, case, settings):
    """单轮、无订单上下文下复现线上路由与检索；不调用 Agent、不写会话与问题池。"""
    from app.agent.workflow import ExitRoute

    state = calibration_state(case)
    state.update(await workflow.classify_intent(state))
    trace = state.get("trace") or {}
    if trace.get("intent_status") == "fallback":
        # 分类超时或失败会落到固定话术；记成 0 分会把服务抖动当成路由结果，交给外层重试。
        raise RuntimeError(f"校准意图分类失败：{trace.get('intent_error')}")
    route = state.get("route")
    if route == ExitRoute.KNOWLEDGE.value:
        retrieved = await workflow.force_knowledge_retrieval(state)
    elif route == ExitRoute.REFUND.value:
        retrieved = await workflow.retrieve_policy(state)
    else:
        retrieved = None
    candidates = list((retrieved or {}).get("retrieval_candidates") or [])
    diagnostics = (retrieved or {}).get("retrieval_diagnostics") or {}
    if diagnostics.get("error"):
        raise RuntimeError(f"校准检索失败：{diagnostics['error']}")
    # 未进入知识出口的题线上不经过证据闸，记 0 分留档；calibrate_run 按出口把它们排除。
    confidence = compute_evidence_confidence(candidates, settings.rerank_min_score)
    score = confidence.score if retrieved is not None and candidates else 0.0
    return {
        "id": case["id"],
        "should_refuse": bool(case.get("should_refuse")),
        "score": score,
        "signals": confidence.signals,
        "route": route,
        "intent": state.get("intent"),
        "queries": (retrieved or {}).get("expanded_queries") or [],
    }


def calibrate_run(settings):
    from app.factory import create_app
    from app.rag_eval.data import load_dataset

    cases = verified_calibration_cases(load_dataset())
    app = create_app(settings)
    from app.rag_eval.engine import knowledge_snapshot
    knowledge = knowledge_snapshot(app.state.database)
    cache_path = settings.flywheel_dir / "calibration-progress.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    signature = hashlib.sha256(
        json.dumps(
            {
                "cases": cases,
                "collection": settings.milvus_collection,
                "model": settings.llm_model,
                "reranker": settings.rerank_model,
                "knowledge": knowledge,
                "formula_version": __import__("app.flywheel.confidence", fromlist=["VERSION"]).VERSION,
                "path_version": CALIBRATION_PATH_VERSION,
                "intent_backend": settings.intent_backend,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if cache.get("signature") != signature:
        cache = {"signature": signature, "samples": {}}
    counter = [0]

    workflow = online_workflow(app, settings)

    async def one(case, semaphore):
        existing = cache["samples"].get(case["id"])
        if existing:
            return existing
        for attempt in range(3):
            try:
                async with semaphore:
                    sample = await online_sample(workflow, case, settings)
                break
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2)
        counter[0] += 1
        cache["samples"][case["id"]] = sample
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cache, ensure_ascii=False))
        temporary.replace(cache_path)
        print(f"校准检索 {len(cache['samples'])}/{len(cases)}", flush=True)
        return sample

    async def collect():
        # 模型客户端的连接池绑定事件循环，全部样本在同一个循环里并发。
        semaphore = asyncio.Semaphore(min(settings.rag_eval_concurrency, 5))
        return await asyncio.gather(*(one(case, semaphore) for case in cases))

    all_samples = list(asyncio.run(collect()))
    samples = [x for x in all_samples if x.get("route") in GATED_ROUTES]
    # 每五题留一题验证，避免在同一批数据上选阈值又宣称验证。
    training = [x for i, x in enumerate(samples) if i % 5]
    validation = [x for i, x in enumerate(samples) if not i % 5]
    result = calibrate(training)
    threshold = result["recommended_threshold"]

    def errors(items):
        answerable = [x for x in items if not x["should_refuse"]]
        refusable = [x for x in items if x["should_refuse"]]
        return {
            "correct": sum((x["score"] >= threshold) != x["should_refuse"] for x in items),
            "total": len(items),
            "false_refusal_rate": sum(x["score"] < threshold for x in answerable) / len(answerable) if answerable else None,
            "false_positive_rate": sum(x["score"] >= threshold for x in refusable) / len(refusable) if refusable else None,
            "false_positive_ids": [x["id"] for x in refusable if x["score"] >= threshold],
            "answerable": len(answerable),
            "refusable": len(refusable),
        }

    result["validation"] = {"samples": validation, **errors(validation)}
    result["gated_overall"] = errors(samples)
    result["excluded"] = [
        {"id": x["id"], "route": x.get("route"), "should_refuse": x["should_refuse"]}
        for x in all_samples if x.get("route") not in GATED_ROUTES
    ]
    result["path_version"] = CALIBRATION_PATH_VERSION
    result["routes"] = dict(sorted(Counter(x.get("route") for x in all_samples).items(), key=lambda kv: str(kv[0])))
    result["model"] = settings.rerank_model
    result["collection"] = settings.milvus_collection
    result["dataset_version"] = cases[0].get("dataset_version")
    result["dataset_fingerprint"] = hashlib.sha256(
        json.dumps(samples, sort_keys=True).encode()
    ).hexdigest()
    report(settings, "confidence_calibration", result)


def evaluate(settings, database, triggered_by, resume=None):
    from app.rag_eval.manager import EvaluationManager

    manager = EvaluationManager(settings, database)
    handle = manager._lock()
    try:
        if resume:
            run = manager.resume(resume, launch=False, _handle=handle)
        else:
            run = manager.create(mode="end_to_end", launch=False, triggered_by=triggered_by, _handle=handle)
        asyncio.run(manager.execute(run["id"]))
    finally:
        handle.close()
    from app.rag_eval.trend import eligible, historical_context

    completed = manager.storage.get_run(run["id"])
    context = historical_context(manager) if completed.get("scope") is None else {}
    if not eligible(completed, **context):
        raise ValueError("评估未完整成功，不写趋势成功记录")
    with database.session() as db:
        runs = [
            {"id": row.id, "metrics": row.metrics, "created_at": row.created_at.isoformat()}
            for row in db.scalars(select(EvalRun).order_by(EvalRun.created_at.desc(), EvalRun.id.desc()).limit(10))
        ]
    comparisons = []
    for newer, older in itertools.pairwise(runs):
        if (
            newer["metrics"]["dataset_fingerprint"]
            != older["metrics"]["dataset_fingerprint"]
        ):
            continue
        for name in ("recall@5", "recall@10", "mrr", "faithfulness", "correct_refusal"):
            a, b = (
                newer["metrics"].get(name, {}).get("value"),
                older["metrics"].get(name, {}).get("value"),
            )
            if a is not None and b is not None:
                comparisons.append(
                    {
                        "metric": name,
                        "delta": a - b,
                        "change": "↓ ⚠" if a < b else "↑" if a > b else "→",
                    }
                )
    report(settings, "eval_trend", {"runs": runs, "comparisons": comparisons})


def knowledge_for_suggestions(settings, database):
    """建议答案参考当前知识；跳过查询理解，检索本身不再调用对话模型。"""
    from app.knowledge.retrieval import KnowledgeBase
    from app.knowledge.vector_store import MilvusVectorStore
    from app.model import build_embedding_model, build_reranker_model

    return KnowledgeBase(
        database=database,
        store=MilvusVectorStore(
            settings.milvus_uri, settings.milvus_collection, hybrid=True
        ),
        embeddings=build_embedding_model(settings),
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
        strategy=settings.retrieval_strategy,
        reranker=build_reranker_model(settings),
        rerank_min_score=settings.rerank_min_score,
        rerank_top_k=settings.rerank_top_k,
    )


def main():
    parser = argparse.ArgumentParser(description="客服观测与数据飞轮批处理")
    parser.add_argument(
        "job",
        choices=[
            "flywheel",
            "refresh-suggestions",
            "cost-report",
            "calibrate-confidence",
            "eval-flywheel",
            "eval-trend-backfill",
        ],
    )
    parser.add_argument("--resume", help="继续同配置下未完成的评估运行")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--triggered-by", choices=["手动", "定时"], default="手动")
    args = parser.parse_args()
    settings = load_settings()
    database = Database(settings.database_url)
    if args.limit < 1 or args.days < 1:
        parser.error("limit 和 days 必须大于0")
    if args.job in {"flywheel", "refresh-suggestions"}:
        from app.model import build_chat_model

        action = process_pending if args.job == "flywheel" else refresh_suggestions
        print(
            asyncio.run(
                action(
                    database,
                    build_chat_model(settings),
                    settings,
                    limit=args.limit,
                    knowledge=knowledge_for_suggestions(settings, database),
                )
            ),
            flush=True,
        )
    else:
        with job_lock(settings.flywheel_dir, args.job):
            if args.job == "cost-report":
                cost(settings, args.days)
            elif args.job == "calibrate-confidence":
                calibrate_run(settings)
            elif args.job == "eval-trend-backfill":
                from app.rag_eval.manager import EvaluationManager
                from app.rag_eval.trend import backfill

                print(json.dumps(backfill(EvaluationManager(settings, database)), ensure_ascii=False), flush=True)
            else:
                evaluate(settings, database, args.triggered_by, args.resume)


if __name__ == "__main__":
    main()
