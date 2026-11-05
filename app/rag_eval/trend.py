from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from statistics import mean

from sqlalchemy import select

from ..db.models import EvalRun
from .data import EVALUATIONS_DIR, load_dataset
from .report import case_retrieval, generation_report


def eligible(run: dict, *, full_ids_by_version: dict[str, set[str]] | None = None) -> bool:
    if (run.get("mode") != "end_to_end" or run["status"] != "completed"
            or run.get("failed") or run.get("generation_failed")):
        return False
    if run.get("scope") is not None:
        return run["scope"] == "full"
    expected = (full_ids_by_version or {}).get(run.get("dataset_version"))
    return expected is not None and len(run["case_ids"]) == len(expected) and set(run["case_ids"]) == expected


def persist(database, storage, run: dict, *, full_ids_by_version=None) -> bool:
    if not eligible(run, full_ids_by_version=full_ids_by_version):
        raise ValueError("评估未完整成功，不写趋势成功记录")
    cases = {case["id"]: case for case in run["snapshot"]["cases"]}
    values = [
        case_retrieval(cases[row["id"]], row.get("hits", []))
        for row in storage.retrievals(run["id"])
        if row["strategy"] == "hybrid_rerank" and row.get("status", "completed") == "completed"
    ]
    metrics = {}
    for name in ("recall@5", "recall@10", "mrr"):
        valid = [row[name] for row in values if row[name] is not None]
        metrics[name] = {"value": mean(valid) if valid else None, "n": len(valid)}
    metrics.update(generation_report(run, storage.results(run["id"]))["metrics"])
    metrics.update(
        run_id=run["id"],
        strategy="hybrid_rerank",
        dataset_version=next(iter(cases.values())).get("dataset_version") if cases else None,
        dataset_fingerprint=hashlib.sha256(
            json.dumps(run["snapshot"]["cases"], sort_keys=True).encode()
        ).hexdigest(),
        knowledge_version=run["knowledge_version"],
        config=run["snapshot"]["config"],
    )
    completed_at = datetime.fromisoformat(run["updated_at"])
    if completed_at.tzinfo is None:
        raise ValueError("评估完成时间缺少时区")
    completed_at = completed_at.astimezone(timezone.utc).replace(tzinfo=None, microsecond=0)
    with database.session() as db:
        if any(row.metrics.get("run_id") == run["id"] for row in db.scalars(select(EvalRun))):
            return False
        db.add(EvalRun(triggered_by=run.get("triggered_by", "手动"), dataset_size=len(cases),
                       metrics=metrics, created_at=completed_at))
        db.commit()
    return True


def historical_context(manager):
    current = manager.dataset_loader()
    historical = load_dataset(EVALUATIONS_DIR / "pet300")
    full_ids_by_version = {}
    for cases in (current, historical):
        if cases:
            version = cases[0]["dataset_version"]
            if any(case["dataset_version"] != version for case in cases):
                raise ValueError("评估题集包含多个版本")
            full_ids_by_version[version] = {case["id"] for case in cases}
    return {"full_ids_by_version": full_ids_by_version}


def backfill(manager):
    handle = manager._lock()
    try:
        context = historical_context(manager)
        runs = sorted(manager.storage.runs(), key=lambda run: run["updated_at"])
        inserted, skipped = [], []
        for run in runs:
            if not eligible(run, **context):
                skipped.append(run["id"])
            elif persist(manager.database, manager.storage, manager.storage.get_run(run["id"]), **context):
                inserted.append(run["id"])
            else:
                skipped.append(run["id"])
        return {"inserted": inserted, "skipped": skipped}
    finally:
        handle.close()
