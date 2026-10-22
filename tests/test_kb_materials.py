from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import KnowledgeChunk
from app.knowledge.build import build_knowledge
from app.knowledge.chunking import parse_markdown
from app.knowledge.materials import MAX_MATERIAL_BYTES, MaterialNotFound
from app.knowledge.text import content_hash
from app.repositories import knowledge as repo
from tests.fakes import FakeChatModel


MANUAL = {
    "title": "大促发货说明",
    "content_type": "policy",
    "content": "## 发货时间\n\n活动期间订单会在 72 小时内发出。",
}


def test_manual_preview_has_no_side_effects(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post("/api/kb/materials/preview", json=MANUAL)

    assert response.status_code == 200
    payload = response.json()
    assert payload["title"] == "大促发货说明"
    assert payload["chunk_count"] == 1
    assert payload["new_count"] == 1
    assert payload["chunks"][0]["section_path"] == "大促发货说明 > 发货时间"
    assert not Path(app.state.settings.knowledge_dir).exists()
    assert repo.count_chunks(app.state.database) == 0
    assert app.state.embeddings.document_calls == 0
    assert app.state.embeddings.query_calls == 0


def test_upload_preview_accepts_bom_and_wraps_missing_front_matter(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post(
            "/api/kb/materials/preview/upload",
            files={
                "file": (
                    "活动说明.md",
                    "\ufeff## 活动范围\n\n仅限线上订单。".encode("utf-8"),
                    "text/markdown",
                )
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["title"] == "活动说明"
    assert payload["content_type"] == "manual"
    assert payload["chunks"][0]["answer"] == "仅限线上订单。"
    assert not Path(app.state.settings.knowledge_dir).exists()


def test_upload_front_matter_keeps_title_and_type(make_app):
    app = make_app(FakeChatModel())
    text = "---\ntitle: 换货政策\ncontent_type: policy\n---\n\n## 换货\n\n验收后寄出。"
    with TestClient(app) as client:
        response = client.post(
            "/api/kb/materials/preview/upload",
            files={"file": ("policy.md", text.encode(), "text/markdown")},
        )
    assert response.status_code == 200
    assert response.json()["title"] == "换货政策"
    assert response.json()["content_type"] == "policy"


def test_upload_front_matter_with_crlf_is_not_wrapped_again(make_app):
    app = make_app(FakeChatModel())
    text = (
        "---\r\ntitle: 换货政策\r\ncontent_type: policy\r\n---\r\n\r\n"
        "## 换货\r\n\r\n验收后寄出。"
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/kb/materials/preview/upload",
            files={"file": ("policy.md", text.encode(), "text/markdown")},
        )
    assert response.status_code == 200
    assert response.json()["title"] == "换货政策"
    assert response.json()["chunk_count"] == 1


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("bad.txt", b"\xff\xfe", "UTF-8"),
        ("photo.png", b"not an image", ".md 和 .txt"),
        ("big.md", b"x" * (1024 * 1024 + 1), "1 MiB"),
    ],
)
def test_upload_rejects_invalid_material(make_app, filename, data, message):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post(
            "/api/kb/materials/preview/upload",
            files={"file": (filename, data, "application/octet-stream")},
        )
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_material_path_stays_inside_configured_directory(make_app, tmp_path):
    app = make_app(FakeChatModel())
    with pytest.raises(MaterialNotFound):
        app.state.material_store.material_detail("../README.md")
    with TestClient(app) as client:
        response = client.get("/api/kb/materials/..%2FREADME.md")
    assert response.status_code in {404, 422}
    assert response.json()["detail"]


def test_save_is_idempotent_and_preserves_done_status(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        first = client.post("/api/kb/materials/manual", json=MANUAL)
        assert first.status_code == 200, first.text
        assert first.json()["created"] == 1
        name = first.json()["name"]
        path = Path(app.state.settings.knowledge_dir) / name
        assert path.is_file()

        with app.state.database.session() as session:
            row = session.scalars(select(KnowledgeChunk)).one()
            row.vectorize_status = "done"
            row.vector_id = str(row.id)
            row.prev_chunk_id = 12345
            session.commit()
            chunk_id = row.id

        second = client.post("/api/kb/materials/manual", json=MANUAL)

    assert second.status_code == 200
    assert second.json()["reused_file"] is True
    assert second.json()["created"] == 0
    assert second.json()["reused"] == 1
    assert list(Path(app.state.settings.knowledge_dir).glob("*.md")) == [path]
    with app.state.database.session() as session:
        row = session.get(KnowledgeChunk, chunk_id)
        assert row.vectorize_status == "done"
        assert row.prev_chunk_id == 12345


def test_concurrent_upload_requests_serialize_saves(make_app, monkeypatch):
    app = make_app(FakeChatModel())
    store = app.state.material_store
    original = store.save_upload
    entered = threading.Event()
    release = threading.Event()
    active = 0
    peak = 0
    guard = threading.Lock()

    def slow_save(filename: str, data: bytes):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        entered.set()
        release.wait(timeout=3)
        try:
            return original(filename, data)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(store, "save_upload", slow_save)
    first_data = (
        "---\ntitle: 并发一\ncontent_type: manual\n---\n\n## 并发一\n\n正文一。"
    ).encode()
    second_data = (
        "---\ntitle: 并发二\ncontent_type: manual\n---\n\n## 并发二\n\n正文二。"
    ).encode()

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            first = asyncio.create_task(
                client.post(
                    "/api/kb/materials/upload",
                    files={"file": ("one.md", first_data, "text/markdown")},
                )
            )
            assert await asyncio.to_thread(entered.wait, 2)
            second = asyncio.create_task(
                client.post(
                    "/api/kb/materials/upload",
                    files={"file": ("two.md", second_data, "text/markdown")},
                )
            )
            await asyncio.sleep(0.15)
            assert peak == 1
            release.set()
            return await asyncio.gather(first, second)

    responses = asyncio.run(scenario())
    assert [response.status_code for response in responses] == [200, 200]
    assert peak == 1


def test_material_insert_does_not_delete_other_docs_or_mined_chunks(
    make_app, tmp_path
):
    app = make_app(FakeChatModel())
    docs = Path(app.state.settings.knowledge_dir)
    docs.mkdir(parents=True)
    (docs / "existing.md").write_text(
        "---\ntitle: 现有政策\ncontent_type: policy\n---\n\n## 退款\n\n三天内到账。",
        encoding="utf-8",
    )
    build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    before = repo.count_chunks(app.state.database)
    with app.state.database.session() as session:
        session.add(
            KnowledgeChunk(
                category="历史对话 > 退款",
                questions="钱多久到？",
                answer="三天内。",
                content_hash=content_hash("历史对话 > 退款", "钱多久到？", "三天内。"),
                section_path="历史对话 > 退款",
                content_type="qa_mined",
                is_key_clause=False,
                vectorize_status="pending",
            )
        )
        session.commit()

    with TestClient(app) as client:
        response = client.post("/api/kb/materials/manual", json=MANUAL)

    assert response.status_code == 200
    assert repo.count_chunks(app.state.database) == before + 2
    with app.state.database.session() as session:
        types = set(session.scalars(select(KnowledgeChunk.content_type)).all())
    assert "qa_mined" in types


def test_saved_file_survives_database_failure_and_can_be_retried(
    make_app, monkeypatch
):
    app = make_app(FakeChatModel())
    original = repo.insert_material_chunks

    def fail(*args, **kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(repo, "insert_material_chunks", fail)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/api/kb/materials/manual", json=MANUAL)
    assert response.status_code == 500
    files = list(Path(app.state.settings.knowledge_dir).glob("*.md"))
    assert len(files) == 1

    with TestClient(app) as client:
        listed = client.get("/api/kb/materials").json()["materials"]
    assert listed[0]["state"] == "unindexed"
    assert listed[0]["new_count"] == 1

    monkeypatch.setattr(repo, "insert_material_chunks", original)
    with TestClient(app) as client:
        retried = client.post(f"/api/kb/materials/{files[0].name}/retry")
    assert retried.status_code == 200
    assert retried.json()["created"] == 1
    assert repo.count_pending(app.state.database) == 1


def test_material_list_marks_invalid_file_without_hiding_others(make_app):
    store = make_app(FakeChatModel()).state.material_store
    docs = Path(store.docs_dir)
    docs.mkdir(parents=True)
    (docs / "broken.md").write_text("没有 front matter", encoding="utf-8")
    (docs / "good.md").write_text(
        "---\ntitle: 正常政策\ncontent_type: policy\n---\n\n## 退款\n\n三天到账。",
        encoding="utf-8",
    )
    materials = store.list_materials()
    by_name = {item["name"]: item for item in materials}
    assert by_name["broken.md"]["state"] == "error"
    assert by_name["good.md"]["state"] == "unindexed"


def test_unreadable_material_detail_returns_error_state(make_app):
    app = make_app(FakeChatModel())
    docs = Path(app.state.settings.knowledge_dir)
    docs.mkdir(parents=True)
    (docs / "bad.md").write_bytes(b"\xff\xfe\x00\x00")
    (docs / "good.md").write_text(
        "---\ntitle: 正常政策\ncontent_type: policy\n---\n\n## 退款\n\n三天到账。",
        encoding="utf-8",
    )

    with TestClient(app) as client:
        detail = client.get("/api/kb/materials/bad.md")
        good = client.get("/api/kb/materials/good.md")

    assert detail.status_code == 200, detail.text
    payload = detail.json()
    assert payload["state"] == "error"
    assert "UTF-8" in payload["error"]
    assert payload["raw"] == ""
    assert good.status_code == 200
    assert good.json()["state"] == "unindexed"


@pytest.mark.parametrize(
    "body",
    [
        "汉" * (MAX_MATERIAL_BYTES // 3 + 1),
        "x" * (MAX_MATERIAL_BYTES + 1),
    ],
)
def test_manual_body_limit_counts_utf8_bytes(make_app, body):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post(
            "/api/kb/materials/preview",
            json={"title": "大正文", "content_type": "manual", "content": body},
        )
    assert response.status_code == 422
    assert "1 MiB" in response.json()["detail"]
    assert "UTF-8" in response.json()["detail"]
