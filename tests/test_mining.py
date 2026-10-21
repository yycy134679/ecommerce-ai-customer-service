from __future__ import annotations

import asyncio
import json
from pathlib import Path

from sqlalchemy import select

from app.db.models import KnowledgeChunk, QaExtractionStaging
from app.knowledge.mine import mine_history
from tests.fakes import FakeChatModel
from tests.helpers import index_chunks, staging_rows


def write_history(root: Path, conversations: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "demo.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for item in conversations:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return root


def conversation(cid: str, question: str, answer: str) -> dict:
    return {
        "conversation_id": cid,
        "messages": [
            {"role": "customer", "content": question},
            {"role": "agent", "content": answer},
        ],
    }


def run_mine(app, model, history_dir: Path):
    return asyncio.run(
        mine_history(
            database=app.state.database,
            input_dir=history_dir,
            model=model,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            store=app.state.vector_store,
        )
    )


def test_mining_writes_batches_drops_unknown_sessions_and_skips_processed(
    make_app, tmp_path
):
    history = write_history(
        tmp_path / "history",
        [
            conversation("h-1", "可以退吗？", "七天内可以退。"),
            conversation("h-2", "你好", "你好。"),
            conversation("h-3", "发票怎么开？", "在订单详情页申请。"),
        ],
    )
    model = FakeChatModel(
        structured_queue=[
            {
                "items": [
                    {
                        "conversation_id": "h-1",
                        "question": "可以退吗？",
                        "answer": "七天内可以退。",
                        "category": "退货",
                    },
                    {
                        "conversation_id": "not-in-batch",
                        "question": "编造的问题",
                        "answer": "编造的答案",
                        "category": "其他",
                    },
                ]
            },
            {"items": []},
        ]
    )
    app = make_app(model, mining_batch_size=2, dedupe_threshold=0.5)

    report = run_mine(app, model, history)
    stored = staging_rows(app)
    assert report.batches_run == 2
    assert report.extracted_rows == 1
    assert [row.question for row in stored] == ["可以退吗？", ""]
    assert stored[0].source_ref == "demo.jsonl#h-1"
    assert stored[1].source_ref == "__batch__"
    assert stored[0].status == "kept"
    assert stored[1].status == "discarded"

    calls = model.structured_calls
    second = run_mine(app, model, history)
    assert second.batches_skipped == 2
    assert second.batches_run == 0
    assert model.structured_calls == calls


def test_empty_extraction_batch_is_idempotent(make_app, tmp_path):
    history = write_history(
        tmp_path / "history",
        [conversation("h-1", "你好", "你好。")],
    )
    model = FakeChatModel(structured_queue=[{"items": []}])
    app = make_app(model, mining_batch_size=20)

    first = run_mine(app, model, history)
    assert first.extracted_rows == 0
    assert model.structured_calls == 1
    assert staging_rows(app)[0].status == "discarded"

    second = run_mine(app, model, history)
    assert second.batches_skipped == 1
    assert model.structured_calls == 1


def test_similar_questions_merge_and_longest_answer_wins(make_app, tmp_path):
    history = write_history(
        tmp_path / "history",
        [
            conversation("h-1", "退款多久能到账？", "通常 1 到 3 个工作日到账。"),
            conversation("h-2", "退款多久能到账呢？", "退款原路退回，通常 1 到 3 个工作日到账，具体以支付渠道为准。"),
        ],
    )
    model = FakeChatModel(
        structured_queue=[
            {
                "items": [
                    {
                        "conversation_id": "h-1",
                        "question": "退款多久能到账？",
                        "answer": "通常 1 到 3 个工作日到账。",
                        "category": "退款",
                    },
                    {
                        "conversation_id": "h-2",
                        "question": "退款多久能到账呢？",
                        "answer": "退款原路退回，通常 1 到 3 个工作日到账，具体以支付渠道为准。",
                        "category": "退款",
                    },
                ]
            }
        ]
    )
    app = make_app(model, mining_batch_size=20, dedupe_threshold=0.5)

    report = run_mine(app, model, history)
    assert report.kept == 1
    assert report.discarded == 1
    with app.state.database.session() as session:
        chunk = session.scalar(select(KnowledgeChunk))
        assert chunk is not None
        assert chunk.content_type == "qa_mined"
        assert chunk.section_path == "历史对话 > 退款"
        assert chunk.questions.splitlines() == ["退款多久能到账呢？", "退款多久能到账？"]
        assert chunk.answer.endswith("以支付渠道为准。")
        assert chunk.vectorize_status == "done"
        statuses = session.scalars(
            select(QaExtractionStaging.status).order_by(QaExtractionStaging.id)
        ).all()
        assert list(statuses) == ["discarded", "kept"]


def test_group_duplicate_with_existing_knowledge_is_discarded(make_app, tmp_path):
    history = write_history(
        tmp_path / "history",
        [
            conversation("h-1", "退款多久能到账？", "通常 1 到 3 个工作日到账。"),
        ],
    )
    model = FakeChatModel(
        structured_queue=[
            {
                "items": [
                    {
                        "conversation_id": "h-1",
                        "question": "退款多久能到账呀？",
                        "answer": "通常 1 到 3 个工作日到账，具体以支付渠道为准。",
                        "category": "退款",
                    }
                ]
            }
        ]
    )
    app = make_app(model, mining_batch_size=20, dedupe_threshold=0.5)
    index_chunks(
        app,
        [
            {
                "category": "商品常见问题 > 退款",
                "questions": "退款多久到账？",
                "answer": "通常 1 到 3 个工作日到账，具体以支付渠道为准。",
            }
        ],
    )

    report = run_mine(app, model, history)
    assert report.kept == 0
    assert report.duplicate_groups == 1
    with app.state.database.session() as session:
        assert len(session.scalars(select(KnowledgeChunk)).all()) == 1
        assert session.scalars(select(QaExtractionStaging.status)).all() == [
            "discarded"
        ]
