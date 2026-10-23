from __future__ import annotations

import asyncio
import fcntl
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .data import load_dataset, STRATEGIES, summarize
from .engine import EvaluationEngine, knowledge_snapshot
from .report import build, markdown
from .retrieval_pass import run as run_retrieval
from .storage import RunStorage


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
                    self.storage.save_run(run)
        finally:
            handle.close()

    def snapshot(self, cases):
        fields = ("milvus_uri", "milvus_collection", "embedding_base_url", "embedding_model", "rerank_base_url",
                  "rerank_model", "rerank_min_score", "retrieval_min_score", "llm_base_url", "llm_model",
                  "llm_temperature", "llm_reasoning_effort", "structured_output_method", "tool_timeout_seconds",
                  "tool_max_retries", "retrieval_timeout_seconds", "shop_name", "history_max_tokens")
        sources = ("services/chat.py", "knowledge/retrieval.py", "knowledge/understanding.py", "knowledge/answering.py",
                   "knowledge/vector_store.py", "knowledge/reranking.py", "prompts.py", "tools/business.py", "tools/executor.py", "tools/registry.py", "rag_eval/engine.py", "rag_eval/data.py", "rag_eval/retrieval_pass.py", "rag_eval/report.py", "rag_eval/manager.py")
        app = Path(__file__).resolve().parents[1]
        return {"config": {k: getattr(self.settings, k) for k in fields}, "cases": cases,
                "knowledge": knowledge_snapshot(self.database),
                "implementation": {p: (app / p).read_text() for p in sources}}

    def create(self, ids=None, buckets=None, launch=True):
        handle = self._lock()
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
                   "collection": "rag_eval_" + run_id, "snapshot": snapshot, "mode": "retrieval"}
            self.storage.save_run(run)
            self._set_cancel(run_id, False)
            if launch:
                self._launch(run_id, handle)
                handle = None
            return self.public(run)
        finally:
            if handle:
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

    def resume(self, run_id):
        handle = self._lock()
        try:
            run = self.storage.get_run(run_id)
            if run.get("mode") != "retrieval":
                raise ValueError("旧运行包含已移除的生成评估，请新建检索评估；历史结果仍可查看")
            cases = [c for c in self.dataset_loader() if c["id"] in run["case_ids"]]
            if self.snapshot(cases) != run["snapshot"]:
                raise ValueError("知识、标注、模型配置或实现已变化，请新建运行，不能混合续跑")
            if run["completed"] == run["total"]:
                raise ValueError("该运行已全部完成，请新建运行重跑")
            self._set_cancel(run_id, False)
            run.update(status="queued", message="继续未完成与失败组合", updated_at=now())
            self.storage.save_run(run)
            self._launch(run_id, handle)
            handle = None
            return self.public(run)
        finally:
            if handle:
                handle.close()

    def _launch(self, run_id, handle):
        def work():
            try:
                asyncio.run(self.execute(run_id))
            finally:
                handle.close()
        threading.Thread(target=work, name="rag-evaluation", daemon=True).start()

    async def execute(self, run_id):
        run = self.storage.get_run(run_id)
        engine = None
        try:
            run.update(status="running", updated_at=now())
            self.storage.save_run(run)
            engine = self.engine_factory(self.settings, self.storage.root, run)
            await asyncio.to_thread(engine.prepare)
            run.update(retrieved=len(self.storage.retrievals(run_id)), message="检索段开始", updated_at=now())
            self.storage.save_run(run)
            await self.retrieval_runner(engine, self.storage, run_id, run["snapshot"]["cases"], run, self.cancelled)
            if self.cancelled(run_id):
                run.update(status="paused", message="已停止，检索结果保留", updated_at=now())
                self.storage.save_run(run)
                return
            run.update(completed=len(self.storage.retrievals(run_id)), failed=0,
                       status="completed", message="检索评估结束", updated_at=now())
        except Exception as exc:
            run.update(status="interrupted", message=f"评估准备失败：{type(exc).__name__}；可修复后继续", updated_at=now())
        finally:
            if engine is not None:
                engine.database.engine.dispose()
            self.storage.save_run(run)
            folder = self.storage.root / run_id
            folder.mkdir(exist_ok=True)
            results = self.storage.results(run_id)
            (folder / "report.md").write_text(
                markdown(build(run, results, self.storage.ledger_state(run_id), self.storage.retrievals(run_id))))

    @staticmethod
    def public(run):
        return {**{k: v for k, v in run.items() if k != "snapshot"}, "config": run["snapshot"]["config"]}

    def list_runs(self):
        self._recover()
        return [self.public(r) for r in self.storage.runs()]

    def detail(self, run_id):
        self._recover()
        run = self.storage.get_run(run_id)
        results = self.storage.results(run_id)
        return {"run": self.public(run), "summary": summarize(results),
                "buckets": {b: summarize([r for r in results if r["bucket"] == b]) for b in sorted({r["bucket"] for r in results})},
                "results": results, "cases": run["snapshot"]["cases"]}
