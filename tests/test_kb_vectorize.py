from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from app.db.models import KnowledgeChunk
from app.knowledge.text import content_hash
from app.knowledge.vector_store import InMemoryVectorStore
from app.knowledge.vectorization import VectorizationTasks
from app.repositories import knowledge as repo
from tests.fakes import FakeChatModel, FakeEmbeddings


def add_pending(app, questions: str, answer: str) -> int:
    with app.state.database.session() as session:
        row = KnowledgeChunk(
            category="测试",
            questions=questions,
            answer=answer,
            content_hash=content_hash("测试", questions, answer),
            section_path="测试",
            content_type="manual",
            is_key_clause=False,
            vectorize_status="pending",
        )
        session.add(row)
        session.commit()
        return row.id


def wait_for_task(client: TestClient, timeout: float = 3.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get("/api/kb/vectorize").json()
        if not payload["running"]:
            return payload
        time.sleep(0.02)
    raise AssertionError("向量化任务没有在超时前结束")


def test_vectorize_all_pending_and_recover_after_failure(make_app):
    app = make_app(FakeChatModel())
    app.state.vector_tasks = VectorizationTasks(batch_size=1)
    ids = [add_pending(app, f"问题{i}", f"答案{i}") for i in range(3)]
    app.state.embeddings.fail_on_document_call = 2

    with TestClient(app) as client:
        started = client.post("/api/kb/vectorize")
        assert started.status_code == 202
        failed = wait_for_task(client)
        assert failed["error"]
        assert failed["processed"] == 1
        assert repo.count_pending(app.state.database) == 2

        app.state.embeddings.fail_on_document_call = None
        retried = client.post("/api/kb/vectorize")
        assert retried.status_code == 202
        finished = wait_for_task(client)

    assert finished["error"] is None
    assert finished["processed"] == 2
    assert repo.count_pending(app.state.database) == 0
    assert app.state.vector_store.ids == set(ids)


class BlockingEmbeddings(FakeEmbeddings):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.started.set()
        self.release.wait(timeout=3)
        return super().embed_documents(texts)


def test_duplicate_start_returns_same_task_and_blocks_save(make_app):
    app = make_app(FakeChatModel())
    embeddings = BlockingEmbeddings()
    app.state.embeddings = embeddings
    add_pending(app, "问题", "答案")

    with TestClient(app) as client:
        first = client.post("/api/kb/vectorize").json()
        assert embeddings.started.wait(timeout=2)
        second = client.post("/api/kb/vectorize").json()
        assert second["running"] is True
        assert second["run_id"] == first["run_id"]

        blocked = client.post(
            "/api/kb/materials/manual",
            json={"title": "测试", "content_type": "manual", "content": "正文"},
        )
        assert blocked.status_code == 409
        blocked_upload = client.post(
            "/api/kb/materials/upload",
            files={
                "file": (
                    "测试.md",
                    b"---\ntitle: \xe6\xb5\x8b\xe8\xaf\x95\ncontent_type: manual\n---\n\n## \xe6\xb5\x8b\xe8\xaf\x95\n\n\xe6\xad\xa3\xe6\x96\x87\xe3\x80\x82",
                    "text/markdown",
                )
            },
        )
        assert blocked_upload.status_code == 409
        embeddings.release.set()
        finished = wait_for_task(client)

    assert finished["running"] is False
    assert finished["pending_now"] == 0


def test_new_collection_resets_done_and_rebuilds(make_app):
    app = make_app(FakeChatModel())
    chunk_id = add_pending(app, "问题", "答案")
    repo.mark_vectorized(app.state.database, [(chunk_id, str(chunk_id))])
    app.state.vector_store = InMemoryVectorStore(is_new=True)

    with TestClient(app) as client:
        response = client.post("/api/kb/vectorize")
        assert response.status_code == 202
        snapshot = wait_for_task(client)

    assert snapshot["error"] is None
    assert snapshot["total"] == 1
    assert app.state.vector_store.ids == {chunk_id}
    assert repo.count_pending(app.state.database) == 0


def test_status_exposes_pending_and_search_threshold(make_app):
    app = make_app(FakeChatModel(), retrieval_top_k=4, retrieval_min_score=0.61)
    add_pending(app, "问题", "答案")
    with TestClient(app) as client:
        response = client.get("/api/kb/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["chunks"]["pending"] == 1
    assert payload["search"] == {"top_k": 4, "min_score": 0.61}
