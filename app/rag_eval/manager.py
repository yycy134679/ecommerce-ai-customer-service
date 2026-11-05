from __future__ import annotations

import asyncio
import fcntl
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .data import load_dataset, summarize
from .engine import EvaluationEngine, knowledge_snapshot
from .report import build, markdown
from .retrieval_pass import run as run_retrieval
from .storage import RunStorage
from .generation_pass import run as run_generation
from .execution import exception_details
from ..knowledge.evidence_policy import RUBRIC_VERSION


def now():
    return datetime.now(timezone.utc).isoformat()


class EvaluationBusy(ValueError):
    pass


class EvaluationManager:
    def __init__(self, settings, database, root: Path | None = None, dataset_loader=load_dataset,
                 engine_factory=EvaluationEngine, retrieval_runner=run_retrieval):
        self.settings, self.database = settings, database
        self.storage = RunStorage(root or settings.rag_eval_dir)
        self.dataset_loader, self.engine_factory = dataset_loader, engine_factory
        self.retrieval_runner = retrieval_runner
        with self.storage.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS controls (run_id TEXT PRIMARY KEY, cancel INTEGER NOT NULL)")

    def _lock(self):
        handle = (self.storage.root / "worker.lock").open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise EvaluationBusy("已有评估任务在运行，请先停止或等待完成") from None
        return handle

    def _recover(self):
        try:
            handle = self._lock()
        except EvaluationBusy:
            return
        try:
            for run in self.storage.runs():
                if run["status"] in {"running", "queued"}:
                    run.update(status="interrupted", message="进程已停止，可继续未完成组合", updated_at=now())
                    self.storage.update_run(run)
        finally:
            handle.close()

    def snapshot(self, cases):
        fields = ("milvus_uri", "milvus_collection", "embedding_base_url", "embedding_model", "embedding_text_format", "rerank_base_url",
                  "rerank_model", "rerank_min_score", "retrieval_min_score", "llm_base_url", "llm_model",
                  "llm_temperature", "llm_reasoning_effort", "structured_output_method", "tool_timeout_seconds",
                  "tool_max_retries", "retrieval_timeout_seconds", "shop_name", "history_max_tokens", "rag_eval_concurrency")
        sources = ("knowledge/retrieval.py", "knowledge/understanding.py", "knowledge/answering.py", "knowledge/evidence_policy.py",
                   "knowledge/vector_store.py", "knowledge/reranking.py", "prompts.py", "tools/business.py", "tools/executor.py", "tools/registry.py", "rag_eval/engine.py", "rag_eval/data.py", "rag_eval/retrieval_pass.py", "rag_eval/report.py", "rag_eval/manager.py", "rag_eval/generation_pass.py", "rag_eval/judging.py", "rag_eval/storage.py", "rag_eval/execution.py", "model.py")
        app = Path(__file__).resolve().parents[1]
        return {"rubric_version": RUBRIC_VERSION, "config": {k: getattr(self.settings, k) for k in fields}, "cases": cases,
                "knowledge": knowledge_snapshot(self.database),
                "implementation": {p: (app / p).read_text() for p in sources}}

    def create(self, ids=None, buckets=None, launch=True, mode="retrieval", triggered_by="手动", _handle=None):
        if mode not in {"retrieval", "end_to_end"}:
            raise ValueError("未知评估模式")
        if _handle is not None and launch:
            raise ValueError("持有外部文件锁时不能启动后台评估")
        handle = _handle or self._lock()
        try:
            cases = self.dataset_loader()
            if ids:
                if set(ids) - {c["id"] for c in cases}:
                    raise ValueError("含不存在的题号")
                cases = [c for c in cases if c["id"] in ids]
            if buckets:
                if set(buckets) - {c["bucket"] for c in cases}:
                    raise ValueError("含不存在的分桶")
                cases = [c for c in cases if c["bucket"] in buckets]
            if not cases:
                raise ValueError("请选择至少一道题")
            run_id = uuid4().hex
            snapshot = self.snapshot(cases)
            run = {"id": run_id, "created_at": now(), "updated_at": now(), "status": "queued",
                   "total": len(cases) * 4, "completed": 0, "failed": 0, "case_ids": [c["id"] for c in cases],
                   "knowledge_version": f"{self.settings.milvus_collection} / {len(snapshot['knowledge'])} 块",
                   "dataset_version": cases[0].get("dataset_version", "custom"),
                   "issue_count": sum(bool(c["issues"]) for c in cases), "message": "等待建立知识快照",
                   "collection": "rag_eval_" + run_id, "snapshot": snapshot, "mode": mode,
                   "scope": "full" if ids is None and buckets is None else "subset",
                   "triggered_by": triggered_by,
                   "generation_total": len(cases) if mode == "end_to_end" else 0,
                   "generated": 0, "generation_completed": 0, "generation_failed": 0,
                   "retrieval_failed": 0}
            self.storage.save_run(run)
            self._set_cancel(run_id, False)
            if launch:
                self._launch(run_id, handle)
                handle = None
            return self.public(run)
        finally:
            if handle and _handle is None:
                handle.close()

    def _set_cancel(self, run_id, value):
        with self.storage.connect() as db:
            db.execute("INSERT OR REPLACE INTO controls VALUES (?,?)", (run_id, int(value)))

    def cancelled(self, run_id):
        with self.storage.connect() as db:
            row = db.execute("SELECT cancel FROM controls WHERE run_id=?", (run_id,)).fetchone()
        return bool(row and row[0])

    def stop(self, run_id):
        self.storage.get_run(run_id)
        self._set_cancel(run_id, True)
        return {"message": "已请求停止；当前组合结束后保留结果并停止"}

    def resume(self, run_id, *, launch=True, _handle=None):
        if _handle is not None and launch:
            raise ValueError("持有外部文件锁时不能启动后台评估")
        handle = _handle or self._lock()
        try:
            run = self.storage.get_run(run_id)
            if run.get("mode") not in {"retrieval", "end_to_end"}:
                raise ValueError("旧运行包含已移除的生成评估，请新建运行；历史结果仍可查看")
            cases = [c for c in self.dataset_loader() if c["id"] in run["case_ids"]]
            if self.snapshot(cases) != run["snapshot"]:
                raise ValueError("知识、标注、模型配置或实现已变化，请新建运行，不能混合续跑")
            if (run["completed"] == run["total"] and
                    run.get("generation_completed", 0) == run.get("generation_total", 0)):
                raise ValueError("该运行已全部完成，请新建运行重跑")
            self._set_cancel(run_id, False)
            run.update(status="queued", message="继续未完成与失败组合", updated_at=now())
            self.storage.update_run(run)
            if launch:
                self._launch(run_id, handle)
                handle = None
            return self.public(run)
        finally:
            if handle and _handle is None:
                handle.close()

    def _launch(self, run_id, handle):
        def work():
            try:
                asyncio.run(self.execute(run_id))
            finally:
                handle.close()
        threading.Thread(target=work, name="rag-evaluation", daemon=True).start()

    async def _pipeline(self, engine, run_id, run):
        """检索生产就绪题目，生成工作协程立即消费；续跑先使用已存证据。"""
        cases = run["snapshot"]["cases"]
        ready, queued = asyncio.Queue(), set()

        def enqueue(case):
            if case["id"] not in queued:
                queued.add(case["id"])
                ready.put_nowait(case)

        cached = {r["id"] for r in self.storage.retrievals(run_id)
                  if r["strategy"] == "hybrid_rerank" and r.get("status", "completed") == "completed"}
        for case in cases:
            if case["id"] in cached:
                enqueue(case)

        async def retrieve():
            try:
                await self.retrieval_runner(engine, self.storage, run_id, cases, run, self.cancelled,
                                            on_retrieval=enqueue)
            finally:
                for _ in range(self.settings.rag_eval_concurrency):
                    ready.put_nowait(None)

        async with asyncio.TaskGroup() as group:
            group.create_task(retrieve())
            group.create_task(run_generation(engine, self.storage, run_id, cases, run, self.cancelled, ready=ready))

    async def execute(self, run_id):
        run = self.storage.get_run(run_id)
        engine = None
        try:
            run.update(status="running", updated_at=now())
            self.storage.update_run(run)
            engine = self.engine_factory(self.settings, self.storage.root, run)
            await asyncio.to_thread(engine.prepare)
            run.update(retrieved=sum(r.get("status", "completed") == "completed" for r in self.storage.retrievals(run_id)),
                       message="检索段开始", updated_at=now())
            self.storage.update_run(run)
            if run.get("mode") == "end_to_end":
                await self._pipeline(engine, run_id, run)
            else:
                await self.retrieval_runner(engine, self.storage, run_id, run["snapshot"]["cases"], run, self.cancelled)
            retrievals = self.storage.retrievals(run_id)
            retrieved = sum(r.get("status", "completed") == "completed" for r in retrievals)
            run.update(retrieved=retrieved, completed=retrieved,
                       retrieval_failed=sum(r.get("status") == "failed" for r in retrievals))
            failures = run["retrieval_failed"] + run.get("generation_failed", 0)
            run.update(failed=failures, updated_at=now())
            if self.cancelled(run_id):
                run.update(status="paused", message="已停止，已完成的检索、答案与裁判结果保留")
            else:
                run.update(status="completed_with_errors" if failures else "completed", message="评估结束")
        except Exception as exc:
            run.update(status="interrupted", message=f"评估准备失败：{exception_details(exc, self.settings)}；可修复后继续", updated_at=now())
        finally:
            if engine is not None:
                engine.database.engine.dispose()
            self.storage.update_run(run)
            folder = self.storage.root / run_id
            folder.mkdir(exist_ok=True)
            results = self.storage.results(run_id)
            (folder / "report.md").write_text(
                markdown(build(run, results, self.storage.retrievals(run_id))))
        from .trend import eligible, historical_context, persist

        context = historical_context(self) if run.get("scope") is None else {}
        if eligible(run, **context):
            persist(self.database, self.storage, run, **context)

    @staticmethod
    def public(run):
        return {**{k: v for k, v in run.items() if k != "snapshot"},
                "config": run["snapshot"]["config"] if "snapshot" in run else run.get("config", {})}

    def list_runs(self):
        self._recover()
        return [self.public(r) for r in self.storage.runs()]

    def detail(self, run_id):
        self._recover()
        run = self.storage.get_run(run_id)
        results = self.storage.results(run_id)
        quality_keys = ("answer_coverage", "answer_complete", "faithfulness", "false_refusal", "correct_refusal")
        versions = {}
        for result in results:
            if result.get("status") == "completed":
                versions.setdefault(result["strategy"], set()).add(
                    result.get("judgment", {}).get("rubric_version") or "旧版未记录")
        mixed = {strategy for strategy, values in versions.items() if len(values) > 1}

        def safe_summary(rows):
            summary = summarize(rows)
            for strategy in mixed:
                entry = summary[strategy]
                entry["mixed_versions"] = True
                for key in quality_keys:
                    entry[key], entry[key + "_n"] = None, 0
            return summary

        return {"run": self.public(run), "summary": safe_summary(results),
                "buckets": {b: safe_summary([r for r in results if r["bucket"] == b]) for b in sorted({r["bucket"] for r in results})},
                "results": results, "cases": run["snapshot"]["cases"]}
