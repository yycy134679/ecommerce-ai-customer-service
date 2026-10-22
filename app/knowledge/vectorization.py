from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

from langchain_core.embeddings import Embeddings

from ..db.database import Database
from ..repositories import knowledge as repo
from .vector_store import VectorStore
from .vectorize import vectorize_pending


logger = logging.getLogger(__name__)


class VectorizationBusy(RuntimeError):
    """材料写入与全库向量化不能同时进行。"""


class VectorizationTasks:
    """应用内单任务补齐；状态只保存在内存，pending 由数据库恢复。"""

    def __init__(self, batch_size: int = 32) -> None:
        self._batch_size = batch_size
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._run_id: str | None = None
        self._total = 0
        self._processed = 0
        self._error: str | None = None
        self._message = "尚未运行补齐任务"
        self._started_at: str | None = None
        self._finished_at: str | None = None

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    @contextmanager
    def material_write(self):
        """写入材料期间占住任务锁，阻止任务启动和另一份材料同时写入。"""

        with self._lock:
            if self._running:
                raise VectorizationBusy("向量化任务正在运行")
            yield

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "running": self._running,
                "run_id": self._run_id,
                "total": self._total,
                "processed": self._processed,
                "remaining": max(self._total - self._processed, 0),
                "error": self._error,
                "message": self._message,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
            }

    def start(
        self, database: Database, store: VectorStore, embeddings: Embeddings
    ) -> dict[str, object]:
        with self._lock:
            if self._running:
                return self.snapshot()

            self._total = repo.count_pending(database)
            self._processed = 0
            self._error = None
            self._run_id = uuid4().hex
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._finished_at = None
            self._running = True
            self._message = "正在检查向量库并准备补齐"
            self._thread = threading.Thread(
                target=self._run,
                args=(database, store, embeddings),
                name="kb-vectorize",
                daemon=True,
            )
            self._thread.start()
            return self.snapshot()

    def _run(
        self, database: Database, store: VectorStore, embeddings: Embeddings
    ) -> None:
        try:
            created = store.ensure_collection()
            if created:
                repo.reset_done_to_pending(database)
            with self._lock:
                self._total = repo.count_pending(database)
                self._processed = 0
                self._message = "正在逐批向量化"
            if self._total == 0:
                self._finish("没有待向量化的知识块")
                return

            def on_batch(count: int, _total: int) -> None:
                with self._lock:
                    self._processed += count

            vectorize_pending(
                database,
                store,
                embeddings,
                batch_size=self._batch_size,
                on_batch=on_batch,
            )
            self._finish("补齐完成")
        except Exception as exc:
            logger.warning("knowledge vectorization failed: %s", type(exc).__name__)
            with self._lock:
                self._error = "向量化失败，请检查嵌入服务或 Milvus 后重试"
                self._message = self._error
                self._finished_at = datetime.now(timezone.utc).isoformat()
                self._running = False

    def _finish(self, message: str) -> None:
        with self._lock:
            self._processed = self._total
            self._message = message
            self._running = False
            self._finished_at = datetime.now(timezone.utc).isoformat()
