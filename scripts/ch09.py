"""第九章批处理入口：只通过显式命令运行付费作业。"""

import argparse
import asyncio
import hashlib
import itertools
import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean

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
    """原项目题集仅使用人工确认的标注；冲突题不参与阈值计算。"""
    if not any(case.get("dataset_version") in {"python-original-20261029", "mewhelp-shipping-20261029"} for case in cases):
        return cases
    if not review_path.exists():
        raise ValueError("原项目题集尚无人工确认的阈值标注；请先建立 evaluations/original/calibration-review.json")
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
            raise ValueError(f"题目 {case['id']} 的已确认标注与原题不一致")
        selected.append(case)
    if not any(item['should_refuse'] for item in selected) or not any(not item['should_refuse'] for item in selected):
        raise ValueError("已确认的阈值标注须同时包含可答题和应拒答题")
    return selected


def calibrate_run(settings):
    from app.factory import create_app
    from app.rag_eval.data import load_dataset

    import threading
    from concurrent.futures import ThreadPoolExecutor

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
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if cache.get("signature") != signature:
        cache = {"signature": signature, "samples": {}}
    counter = [0]
    lock = threading.Lock()

    def one(case):
        with lock:
            existing = cache["samples"].get(case["id"])
        if existing:
            return existing
        for attempt in range(3):
            try:
                found = app.state.knowledge.search_with_diagnostics(
                    case["query"], strategy="hybrid_rerank"
                )
                break
            except Exception:
                if attempt == 2:
                    raise
        confidence = compute_evidence_confidence(
            found["results"], settings.rerank_min_score
        )
        sample = {
            "id": case["id"],
            "should_refuse": bool(case.get("should_refuse")),
            "score": confidence.score,
            "signals": confidence.signals,
        }
        with lock:
            counter[0] += 1
            cache["samples"][case["id"]] = sample
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(cache, ensure_ascii=False))
            temporary.replace(cache_path)
            print(f"校准检索 {len(cache['samples'])}/{len(cases)}", flush=True)
        return sample

    with ThreadPoolExecutor(max_workers=min(settings.rag_eval_concurrency, 5)) as pool:
        samples = list(pool.map(one, cases))
    # 每五题留一题验证，避免在同一批数据上选阈值又宣称验证。
    training = [x for i, x in enumerate(samples) if i % 5]
    validation = [x for i, x in enumerate(samples) if not i % 5]
    result = calibrate(training)
    threshold = result["recommended_threshold"]
    result["validation"] = {
        "samples": validation,
        "correct": sum(
            (x["score"] >= threshold) != x["should_refuse"] for x in validation
        ),
        "total": len(validation),
    }
    result["model"] = settings.rerank_model
    result["collection"] = settings.milvus_collection
    result["dataset_version"] = cases[0].get("dataset_version")
    result["dataset_fingerprint"] = hashlib.sha256(
        json.dumps(samples, sort_keys=True).encode()
    ).hexdigest()
    report(settings, "confidence_calibration", result)


def persist_eval(database, manager, run_id, triggered_by):
    from app.rag_eval.report import case_retrieval, generation_report

    run = manager.storage.get_run(run_id)
    if (
        run["status"] != "completed"
        or run.get("failed")
        or run.get("generation_failed")
    ):
        raise ValueError("评估未完整成功，不写趋势成功记录")
    cases = {x["id"]: x for x in run["snapshot"]["cases"]}
    retrievals = manager.storage.retrievals(run_id)
    values = [
        case_retrieval(cases[x["id"]], x.get("hits", []))
        for x in retrievals
        if x["strategy"] == "hybrid_rerank"
        and x.get("status", "completed") == "completed"
    ]
    metrics = {}
    for name in ("recall@5", "recall@10", "mrr"):
        valid = [x[name] for x in values if x[name] is not None]
        metrics[name] = {"value": mean(valid) if valid else None, "n": len(valid)}
    metrics.update(generation_report(run, manager.storage.results(run_id))["metrics"])
    metrics.update(
        run_id=run_id,
        strategy="hybrid_rerank",
        dataset_version=next(iter(cases.values())).get("dataset_version") if cases else None,
        dataset_fingerprint=hashlib.sha256(
            json.dumps(run["snapshot"]["cases"], sort_keys=True).encode()
        ).hexdigest(),
        knowledge_version=run["knowledge_version"],
        config=run["snapshot"]["config"],
    )
    with database.session() as db:
        # 批处理持有跨进程作业锁，运行ID确保重试完成不重复落轮次。
        if not any(
            row.metrics.get("run_id") == run_id for row in db.scalars(select(EvalRun))
        ):
            db.add(
                EvalRun(
                    triggered_by=triggered_by, dataset_size=len(cases), metrics=metrics
                )
            )
            db.commit()
        return [
            {"id": r.id, "metrics": r.metrics, "created_at": r.created_at.isoformat()}
            for r in db.scalars(select(EvalRun).order_by(EvalRun.id.desc()).limit(10))
        ]


def evaluate(settings, database, triggered_by, resume=None):
    from app.rag_eval.manager import EvaluationManager

    manager = EvaluationManager(settings, database)
    if resume:
        import time

        run = manager.resume(resume)
        while manager.storage.get_run(run["id"])["status"] in {"queued", "running"}:
            time.sleep(1)
    else:
        run = manager.create(mode="end_to_end", launch=False)
        asyncio.run(manager.execute(run["id"]))
    runs = persist_eval(database, manager, run["id"], triggered_by)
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
            else:
                evaluate(settings, database, args.triggered_by, args.resume)


if __name__ == "__main__":
    main()
