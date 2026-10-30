from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from app.db.models import KnowledgeChunk
from app.knowledge.build import build_knowledge
from app.knowledge.vector_store import InMemoryVectorStore
from app.knowledge.vectorize import vectorize_pending
from app.repositories import knowledge as repo
from tests.fakes import FakeChatModel


def write_docs(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (root / name).write_text(body.strip() + "\n", encoding="utf-8")
    return root


FAQ_DOC = """
---
title: 商品常见问题
content_type: faq
---

## 退货

### 退货政策是什么？

签收后 7 天内可以退货。

### 支持七天无理由退货吗？

商品完好即可申请。
"""


def rows(app) -> list[KnowledgeChunk]:
    with app.state.database.session() as session:
        items = session.scalars(
            select(KnowledgeChunk).order_by(KnowledgeChunk.id)
        ).all()
        session.expunge_all()
        return list(items)


def test_original_text_format_is_used_for_embedding_and_index(make_app, tmp_path):
    app = make_app(FakeChatModel())
    docs = write_docs(tmp_path / "docs", {"faq.md": FAQ_DOC})
    app.state.vector_store.embedding_text_format = "python-original"
    build_knowledge(app.state.database, docs, app.state.vector_store, app.state.embeddings)
    item = rows(app)[0]
    expected = f"{item.category}\n{item.questions}\n{item.answer}"
    assert expected in app.state.embeddings.embedded_texts
    assert app.state.vector_store._documents[item.id][0] == expected


def test_build_writes_status_pointers_and_is_idempotent(make_app, tmp_path):
    app = make_app(FakeChatModel())
    docs = write_docs(tmp_path / "docs", {"faq.md": FAQ_DOC})

    first = build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    stored = rows(app)
    assert first.created == 2
    assert first.vectorized == 2
    assert len(stored) == 2
    assert all(row.vectorize_status == "done" for row in stored)
    assert [row.vector_id for row in stored] == [str(row.id) for row in stored]
    assert stored[0].prev_chunk_id is None
    assert stored[0].next_chunk_id == stored[1].id
    assert stored[1].prev_chunk_id == stored[0].id
    assert stored[1].next_chunk_id is None
    assert stored[0].category == "商品常见问题 > 退货"
    assert stored[0].questions == "退货政策是什么？"
    assert app.state.vector_store.count() == 2

    calls_before = app.state.embeddings.document_calls
    second = build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    assert second.created == 0
    assert second.unchanged == 2
    assert second.vectorized == 0
    assert app.state.embeddings.document_calls == calls_before
    assert len(rows(app)) == 2


def test_key_clause_marker_updates_metadata_without_revectorizing(make_app, tmp_path):
    app = make_app(FakeChatModel())
    docs = write_docs(
        tmp_path / "docs",
        {
            "policy.md": """
---
title: 退货政策
content_type: policy
---

## 七天无理由退货

签收后 7 天内可以退货。
"""
        },
    )
    build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    assert rows(app)[0].is_key_clause is False

    write_docs(
        docs,
        {
            "policy.md": """
---
title: 退货政策
content_type: policy
---

## 七天无理由退货【关键条款】

签收后 7 天内可以退货。
"""
        },
    )
    app.state.embeddings.embedded_texts.clear()
    report = build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    assert report.updated == 1
    assert report.vectorized == 0
    assert app.state.embeddings.embedded_texts == []
    assert rows(app)[0].is_key_clause is True
    assert rows(app)[0].vectorize_status == "done"


def test_build_adds_changes_deletes_and_cleans_vectors(make_app, tmp_path):
    app = make_app(FakeChatModel())
    docs = write_docs(
        tmp_path / "docs",
        {
            "faq.md": FAQ_DOC,
            "policy.md": """
---
title: 退货政策
content_type: policy
---

## 退款到账时间

通常 1 到 3 个工作日到账。
""",
        },
    )
    build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    original = rows(app)
    removed_hash = next(
        row.content_hash
        for row in original
        if row.questions == "支持七天无理由退货吗？"
    )
    policy_hash = next(
        row.content_hash for row in original if row.questions == "退款到账时间"
    )
    kept_id = next(
        row.id for row in original if row.questions == "退货政策是什么？"
    )

    write_docs(
        docs,
        {
            "faq.md": FAQ_DOC.replace("商品完好即可申请。", "商品完好、吊牌齐全即可申请。"),
            "manual.md": """
---
title: 售后手册
content_type: manual
---

## 换货处理流程

仓库验收后 1 个工作日内发出新商品。
""",
        },
    )
    (docs / "policy.md").unlink()
    app.state.embeddings.embedded_texts.clear()
    report = build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    updated = rows(app)
    updated_ids = {row.id for row in updated}

    assert report.created == 2
    assert report.deleted == 2
    assert kept_id in updated_ids
    assert all(row.content_hash != removed_hash for row in updated)
    assert all(row.content_hash != policy_hash for row in updated)
    assert app.state.vector_store.ids == updated_ids
    embedded = "\n".join(app.state.embeddings.embedded_texts)
    assert "签收后 7 天内可以退货。" not in embedded
    assert "商品完好、吊牌齐全即可申请。" in embedded
    assert "仓库验收后 1 个工作日内发出新商品。" in embedded
    assert "商品完好即可申请。" not in "\n".join(app.state.embeddings.embedded_texts)


def test_new_collection_resets_done_chunks_and_rebuilds(make_app, tmp_path):
    app = make_app(FakeChatModel())
    docs = write_docs(tmp_path / "docs", {"faq.md": FAQ_DOC})
    build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    fresh_store = InMemoryVectorStore(is_new=True)

    report = build_knowledge(
        app.state.database, docs, fresh_store, app.state.embeddings
    )
    assert report.collection_created is True
    assert report.reset == 2
    assert report.vectorized == 2
    assert fresh_store.count() == 2
    assert all(row.vectorize_status == "done" for row in rows(app))


def test_same_title_in_different_files_keeps_pointer_chains_separate(
    make_app, tmp_path
):
    app = make_app(FakeChatModel())
    docs = write_docs(
        tmp_path / "docs",
        {
            "a.md": """
---
title: 同名政策
content_type: policy
---

## 甲一

甲一的内容。

## 甲二

甲二的内容。
""",
            "b.md": """
---
title: 同名政策
content_type: policy
---

## 乙一

乙一的内容。

## 乙二

乙二的内容。
""",
        },
    )
    build_knowledge(
        app.state.database, docs, app.state.vector_store, app.state.embeddings
    )
    by_question = {row.questions: row for row in rows(app)}

    assert by_question["甲一"].next_chunk_id == by_question["甲二"].id
    assert by_question["甲二"].prev_chunk_id == by_question["甲一"].id
    assert by_question["甲二"].next_chunk_id is None
    assert by_question["乙一"].next_chunk_id == by_question["乙二"].id
    assert by_question["乙二"].prev_chunk_id == by_question["乙一"].id
    assert by_question["乙二"].next_chunk_id is None
    assert by_question["甲二"].next_chunk_id != by_question["乙一"].id


def test_vectorization_failure_can_resume_without_duplicate_vectors(
    make_app, tmp_path
):
    app = make_app(FakeChatModel())
    docs = write_docs(tmp_path / "docs", {"faq.md": FAQ_DOC})
    app.state.embeddings.fail_on_document_call = 2

    with pytest.raises(RuntimeError):
        build_knowledge(
            app.state.database,
            docs,
            app.state.vector_store,
            app.state.embeddings,
            batch_size=1,
        )
    assert repo.count_pending(app.state.database) == 1
    assert app.state.vector_store.count() == 1

    app.state.embeddings.fail_on_document_call = None
    build_knowledge(
        app.state.database,
        docs,
        app.state.vector_store,
        app.state.embeddings,
        batch_size=1,
    )
    stored = rows(app)
    assert all(row.vectorize_status == "done" for row in stored)
    assert app.state.vector_store.ids == {row.id for row in stored}
    assert app.state.vector_store.count() == len(stored)


def test_vector_written_before_backfill_is_safely_upserted_again(make_app):
    app = make_app(FakeChatModel())
    with app.state.database.session() as session:
        row = KnowledgeChunk(
            category="退货",
            questions="可以退吗？",
            answer="七天内可以退。",
            content_hash="a" * 64,
            section_path="商品常见问题 > 退货",
            content_type="faq",
            is_key_clause=False,
            vectorize_status="pending",
        )
        session.add(row)
        session.commit()
        chunk_id = row.id

    vector = app.state.embeddings.embed_query("可以退吗？")
    app.state.vector_store.upsert([chunk_id], [vector])
    assert repo.count_pending(app.state.database) == 1

    vectorize_pending(
        app.state.database, app.state.vector_store, app.state.embeddings
    )
    assert app.state.vector_store.ids == {chunk_id}
    assert app.state.vector_store.count() == 1
    assert rows(app)[0].vectorize_status == "done"
