"""原项目口径 RAG 评估的独立运行、存储和续跑。

默认存储为 ``<RAG_EVAL_DIR>-original``，不写当前 ``/rag-eval`` 的
``runs.sqlite``、运行列表或历史报告。
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from uuid import uuid4

from pydantic import SecretStr

from .data import STRATEGIES
from .engine import EvaluationEngine
from .execution import EvaluationStopped
from .manager import EvaluationManager, now
from .original_caliber import (
    ABSENT_BUCKET, COVERAGE_SYSTEM, FAITHFULNESS_SYSTEM, GRADED_BUCKETS,
    MODEL_RE, RAG_ANSWER_SYSTEM,
)
from .original_data import bucket_counts, load_cases, select_cases
from .original_generation import build_models, run as run_generation
from .original_report import build, markdown
from .retrieval_pass import run as run_retrieval


def original_root(settings) -> Path:
    base = Path(settings.rag_eval_dir)
    return base.with_name(base.name + "-original")


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _safe_config(settings) -> dict:
    """保存影响运行的配置，剔除密钥和可能带凭证的数据库地址。"""
    config = {}
    for name in type(settings).model_fields:
        if name == "database_url":
            continue
        value = getattr(settings, name)
        if isinstance(value, SecretStr):
            continue
        if isinstance(value, Path):
            value = str(value)
        config[name] = value
    return config


def _production_sources(app: Path) -> dict[str, str]:
    """生产知识出口图及其直接依赖的源码快照。"""
    names = (
        "agent/workflow.py", "agent/react.py", "agent/state.py", "agent/graph.py",
        "agent/intent.py", "flywheel/confidence.py", "flywheel/selfcheck.py",
        "knowledge/retrieval.py", "knowledge/answering.py", "knowledge/understanding.py",
        "knowledge/reranking.py", "knowledge/vector_store.py", "knowledge/evidence_policy.py",
        "knowledge/text.py", "knowledge/errors.py", "repositories/knowledge.py",
        "repositories/conversations.py", "repositories/messages.py", "services/context.py",
        "tools/registry.py", "tools/executor.py", "tools/business.py", "tools/mcp_client.py",
        "prompts.py", "model.py", "rag_eval/original_caliber.py", "rag_eval/original_data.py",
        "rag_eval/original_gate.py", "rag_eval/original_generation.py",
        "rag_eval/original_manager.py", "rag_eval/original_report.py",
        "rag_eval/original_usage.py",
    )
    extra = [str(path.relative_to(app)) for path in sorted((app / "tools" / "builtin").glob("*.py"))]
    result = {}
    for name in (*names, *extra):
        path = app / name
        if path.exists():
            result[name] = path.read_text(encoding="utf-8")
    return result


class OriginalEvaluationManager(EvaluationManager):
    """与当前评估共享引擎和存储原语，但使用独立模式、目录和报告。"""

    def __init__(self, settings, database, root: Path | None = None, dataset_loader=load_cases,
                 engine_factory=EvaluationEngine, retrieval_runner=run_retrieval,
                 generation_runner=run_generation, model_builder=build_models):
        super().__init__(settings, database, root or original_root(settings), dataset_loader,
                         engine_factory, retrieval_runner)
        self.generation_runner = generation_runner
        self.model_builder = model_builder

    def snapshot(self, cases):
        snapshot = super().snapshot(cases)
        app = Path(__file__).resolve().parents[1]
        snapshot["implementation"].update(_production_sources(app))
        snapshot["config"] = _safe_config(self.settings)
        snapshot["original_caliber_version"] = "original-caliber-20261029"
        snapshot["original_prompts"] = {
            "rag_answer": RAG_ANSWER_SYSTEM, "coverage": COVERAGE_SYSTEM,
            "faithfulness": FAITHFULNESS_SYSTEM,
        }
        snapshot["original_model_guard"] = MODEL_RE.pattern
        return snapshot

    def create(self, ids=None, buckets=None, limit=None, launch=True, skip_gen=False):
        handle = self._lock()
        try:
            cases = select_cases(self.dataset_loader(), ids=ids, buckets=buckets, limit=limit)
            graded = [case for case in cases if case["bucket"] in GRADED_BUCKETS]
            absent = [case for case in cases if case["bucket"] == ABSENT_BUCKET]
            run_id = uuid4().hex
            snapshot = self.snapshot(cases)
            run = {
                "id": run_id, "created_at": now(), "updated_at": now(), "status": "queued",
                "mode": "original_caliber", "dataset_version": cases[0]["dataset_version"],
                "total": len(graded) * 4, "completed": 0, "retrieved": 0, "failed": 0,
                "retrieval_failed": 0, "case_ids": [case["id"] for case in cases],
                "bucket_counts": bucket_counts(cases),
                "knowledge_version": f"{self.settings.milvus_collection} / {len(snapshot['knowledge'])} 块",
                "issue_count": 0, "message": "等待建立知识快照",
                "collection": "rag_eval_original_" + run_id, "snapshot": snapshot,
                "generation_total": 0 if skip_gen else len(graded) * 4,
                "generation_completed": 0, "generation_failed": 0,
                "refusal_expected": len(absent),
                "refusal_total": 0 if skip_gen else len(absent),
                "refusal_completed": 0, "refusal_failed": 0,
                "skip_generation": bool(skip_gen),
                "execution_seconds": 0.0, "total_execution_seconds": 0.0,
                "retrieval_seconds": None, "generation_seconds": None,
            }
            self.storage.save_run(run)
            self._set_cancel(run_id, False)
            if launch:
                self._launch(run_id, handle)
                handle = None
            return self.public(run)
        finally:
            if handle:
                handle.close()

    def resume(self, run_id, launch=True):
        handle = self._lock()
        try:
            run = self.storage.get_run(run_id)
            if run.get("mode") != "original_caliber":
                raise ValueError("该运行不是原项目口径评估，请使用对应入口")
            cases = [case for case in self.dataset_loader() if case["id"] in run["case_ids"]]
            if self.snapshot(cases) != run["snapshot"]:
                raise ValueError("知识、标注、模型配置或实现已变化，请新建运行，不能混合续跑")
            if run.get("status") == "completed" and run.get("failed", 0) == 0:
                raise ValueError("该运行已全部完成，请新建运行重跑")
            self._set_cancel(run_id, False)
            run.update(status="queued", message="继续未完成与失败组合", updated_at=now())
            self.storage.update_run(run)
            if launch:
                self._launch(run_id, handle)
                handle = None
            return self.public(run)
        finally:
            if handle:
                handle.close()

    async def execute(self, run_id):
        run = self.storage.get_run(run_id)
        engine = None
        execution_started = time.monotonic()
        previous_execution_seconds = float(run.get("total_execution_seconds") or 0)
        try:
            run.update(status="running", message="检索段开始", updated_at=now(),
                       execution_seconds=0.0, retrieval_seconds=None, generation_seconds=None)
            self.storage.update_run(run)
            engine = self.engine_factory(self.settings, self.storage.root, run)
            await asyncio.to_thread(engine.prepare)
            cases = run["snapshot"]["cases"]
            graded = [case for case in cases if case["bucket"] in GRADED_BUCKETS]
            retrieval_started = time.monotonic()
            await self.retrieval_runner(engine, self.storage, run_id, graded, run, self.cancelled)
            run["retrieval_seconds"] = round(time.monotonic() - retrieval_started, 3)

            retrievals = self.storage.retrievals(run_id)
            retrieval_failed = sum(row.get("status") == "failed" for row in retrievals)
            retrieved = sum(row.get("status", "completed") == "completed" for row in retrievals)
            run.update(retrieved=retrieved, completed=retrieved, retrieval_failed=retrieval_failed,
                       failed=retrieval_failed, updated_at=now(), message="检索段结束")
            self.storage.update_run(run)

            if not run.get("skip_generation") and not self.cancelled(run_id):
                run.update(message="生成段开始", updated_at=now())
                self.storage.update_run(run)
                generation_started = time.monotonic()
                try:
                    models = self.model_builder(engine)
                    await self.generation_runner(engine, self.storage, run_id, cases, run,
                                                 lambda: self.cancelled(run_id), models=models)
                finally:
                    run["generation_seconds"] = round(time.monotonic() - generation_started, 3)

            results = self.storage.results(run_id)
            gen_rows = [row for row in results if row.get("strategy") in STRATEGIES]
            refusal_rows = [row for row in results if row.get("strategy") == "online_refusal"]
            generation_failed = sum(row.get("status") == "failed" for row in gen_rows)
            refusal_failed = sum(row.get("status") == "failed" for row in refusal_rows)
            run.update(
                generation_completed=sum(row.get("status") == "completed" for row in gen_rows),
                generation_failed=generation_failed,
                refusal_completed=sum(row.get("status") == "completed" for row in refusal_rows),
                refusal_failed=refusal_failed,
                failed=retrieval_failed + generation_failed + refusal_failed,
                updated_at=now(),
            )
            if self.cancelled(run_id):
                run.update(status="paused", message="已停止，已完成结果保留")
            elif run.get("skip_generation"):
                run.update(status="completed_with_errors" if retrieval_failed else "completed",
                           message="评估结束（生成段已跳过）")
            elif run.get("generation_total", 0) > 0 and run["generation_completed"] == 0:
                run.update(status="generation_incomplete",
                           message="生成段未完成：没有成功评分的样本，未按 0 分计入")
            elif run["failed"]:
                run.update(status="completed_with_errors", message="评估结束，有失败组合可续跑")
            else:
                run.update(status="completed", message="评估结束")
        except EvaluationStopped:
            run.update(status="paused", message="已停止，已完成结果保留", updated_at=now())
        except Exception as exc:
            run.update(status="interrupted", message=f"评估中断：{type(exc).__name__}；修复后可继续",
                       updated_at=now())
        finally:
            elapsed = round(time.monotonic() - execution_started, 3)
            run["execution_seconds"] = elapsed
            run["total_execution_seconds"] = round(previous_execution_seconds + elapsed, 3)
            if engine is not None:
                dispose = getattr(getattr(engine, "database", None), "engine", None)
                if dispose is not None:
                    dispose.dispose()
            self.storage.update_run(run)
            try:
                self.write_report(run)
            except Exception as exc:
                run["message"] = f"报告写入失败：{type(exc).__name__}"
                self.storage.update_run(run)

    def write_report(self, run: dict) -> Path:
        folder = self.storage.root / run["id"]
        folder.mkdir(parents=True, exist_ok=True)
        report = build(run, self.storage.retrievals(run["id"]), self.storage.results(run["id"]),
                       run["snapshot"]["cases"])
        _atomic_write(folder / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        _atomic_write(folder / "report.md", markdown(report))
        return folder / "report.json"

    def detail(self, run_id):
        run = self.storage.get_run(run_id)
        return build(run, self.storage.retrievals(run_id), self.storage.results(run_id),
                     run["snapshot"]["cases"])
