import asyncio

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.flywheel.confidence import calibrate, compute_evidence_confidence
from app.flywheel.service import NormalizedGap, process_pending
from tests.fakes import FakeChatModel
from tests.helpers import chat


class GapModel:
    def __init__(self, result):
        self.result = result

    def with_structured_output(self, *args, **kwargs):
        return self

    async def ainvoke(self, messages):
        return self.result


def test_feedback_uses_old_turn_after_next_question_and_is_idempotent(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.9}))
    first = chat(app, "你好", "old-turn")
    turn = next(data["turn_id"] for name, data in first if name == "done")
    chat(app, "第二问", "old-turn")
    with TestClient(app) as client:
        for _ in range(2):
            assert (
                client.post(
                    "/api/feedback",
                    json={
                        "conversation_id": "old-turn",
                        "turn_id": turn,
                        "rating": "down",
                    },
                ).status_code
                == 200
            )
        assert (
            client.post(
                "/api/feedback",
                json={"conversation_id": "other", "turn_id": turn, "rating": "down"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/feedback",
                json={"conversation_id": "old-turn", "turn_id": turn, "rating": "up"},
            ).status_code
            == 200
        )
    with app.state.database.session() as db:
        rows = list(db.scalars(select(LowConfidenceQuestion)))
        assert len(rows) == 1 and rows[0].question == "你好"
        assert rows[0].retrieved_chunks is None


def test_pool_merges_rejected_and_retry_does_not_increment(make_app, tmp_path):
    app = make_app(
        FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.9}),
        flywheel_dir=tmp_path,
    )
    chat(app, "你好", "merge")
    with app.state.database.session() as db:
        gap = ReviewQueue(
            normalized_question="质量问题能退吗",
            review_status="驳回",
            occurrence_count=2,
        )
        db.add(gap)
        db.flush()
        gid = gap.id
        db.add(
            LowConfidenceQuestion(
                question="开胶能退不",
                conversation_id="merge",
                entry_point="user_feedback",
                reason="未解决",
            )
        )
        db.commit()
    model = GapModel(
        NormalizedGap(
            normalized_question="质量问题能退吗",
            matched_question_id=gid,
            ai_suggested_answer="请核实政策",
        )
    )
    assert (
        asyncio.run(process_pending(app.state.database, model, app.state.settings))[
            "merged"
        ]
        == 1
    )
    assert (
        asyncio.run(process_pending(app.state.database, model, app.state.settings))[
            "processed"
        ]
        == 0
    )
    with app.state.database.session() as db:
        gap = db.get(ReviewQueue, gid)
        assert gap.review_status == "驳回" and gap.occurrence_count == 3


def test_invalid_model_id_leaves_pool_retryable(make_app, tmp_path):
    app = make_app(
        FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.9}),
        flywheel_dir=tmp_path,
    )
    chat(app, "你好", "invalid-gap")
    with app.state.database.session() as db:
        db.add(
            LowConfidenceQuestion(
                question="问题",
                conversation_id="invalid-gap",
                entry_point="self_check",
                reason="不足",
            )
        )
        db.commit()
    result = asyncio.run(
        process_pending(
            app.state.database,
            GapModel(
                NormalizedGap(normalized_question="标准问题", matched_question_id=123)
            ),
            app.state.settings,
        )
    )
    assert result["failed"] == 1
    with app.state.database.session() as db:
        assert db.scalar(select(LowConfidenceQuestion)).matched_review_id is None


def test_review_publish_failure_keeps_pending_and_retry_works(
    make_app, tmp_path, monkeypatch
):
    app = make_app(FakeChatModel(), flywheel_dir=tmp_path)
    with app.state.database.session() as db:
        row = ReviewQueue(
            normalized_question="测试知识能查询吗", ai_suggested_answer="示例"
        )
        db.add(row)
        db.commit()
        rid = row.id
    original = app.state.embeddings.embed_documents

    def fail(texts):
        raise RuntimeError("embedding failed")

    monkeypatch.setattr(app.state.embeddings, "embed_documents", fail)
    with TestClient(app) as client:
        url = f"/api/review/{rid}/approve"
        assert (
            client.post(url, json={"approved_answer": "可以查询核准知识"}).status_code
            == 502
        )
        assert (
            client.get(f"/api/review/{rid}").json()["item"]["review_status"] == "待审"
        )
        assert client.post(f"/api/review/{rid}/reject", json={}).status_code == 409
        assert (
            client.post(url, json={"approved_answer": "另一份答案"}).status_code == 409
        )
        monkeypatch.setattr(app.state.embeddings, "embed_documents", original)
        assert (
            client.post(url, json={"approved_answer": "可以查询核准知识"}).status_code
            == 200
        )
        assert client.post(url, json={"approved_answer": "再次发布"}).status_code == 409
    assert app.state.knowledge.search("测试知识能查询吗")


def test_confidence_signal_boundaries_and_calibration():
    assert compute_evidence_confidence([]).score == 0
    one = compute_evidence_confidence([{"score": 0.8, "is_key_clause": True}])
    assert one.signals["margin"] == 0.8 and one.signals["key_clause_hit"]
    assert 0 <= compute_evidence_confidence([{"score": float("nan")}]).score <= 1
    report = calibrate(
        [{"score": 0.8, "should_refuse": False}, {"score": 0.1, "should_refuse": True}]
    )
    assert report["recommended_threshold"] == 0.8


def test_observability_empty_and_job_allowlist(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        data = client.get("/api/observability/overview").json()
        assert data["evaluation"]["runs"] == []
        assert (
            client.post("/api/observability/jobs/unknown-job", json={}).status_code
            == 409
        )
        assert (
            client.post("/api/observability/jobs/eval-flywheel", json={}).status_code
            == 409
        )
        for url in ["/admin", "/review", "/observability"]:
            assert client.get(url).status_code == 200


def test_weak_candidates_snapshot_survives_later_feedback(make_app):
    from tests.test_graph_sse import StaticKnowledge

    report = {
        "results": [
            {
                "id": 7,
                "question": "旧政策",
                "answer": "当时的候选原文",
                "score": 0.01,
                "eligible": False,
            }
        ],
        "diagnostics": {"best_score": 0.01, "batch_eligible": False},
    }
    app = make_app(
        FakeChatModel(structured_args={"intent": "商品咨询", "confidence": 0.99})
    )
    app.state.knowledge = StaticKnowledge(report)
    events = chat(app, "商品怎么保养", "snapshot")
    turn = next(d["turn_id"] for n, d in events if n == "done")
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/feedback",
                json={"conversation_id": "snapshot", "turn_id": turn, "rating": "down"},
            ).status_code
            == 200
        )
    with app.state.database.session() as db:
        rows = list(db.scalars(select(LowConfidenceQuestion)))
        assert {r.entry_point for r in rows} == {"retrieval_low_conf", "user_feedback"}
        assert all(r.retrieved_chunks[0]["answer"] == "当时的候选原文" for r in rows)


def test_selfcheck_rejection_is_separate_pool_entry(make_app, monkeypatch):
    from app.flywheel.selfcheck import Sufficiency
    from tests.test_graph_sse import StaticKnowledge, strong_report

    async def reject(*args):
        return Sufficiency(sufficient=False, reason="核心问题缺少证据")

    monkeypatch.setattr("app.flywheel.selfcheck.check_sufficient", reject)
    app = make_app(
        FakeChatModel(structured_args={"intent": "商品咨询", "confidence": 0.99}),
        evidence_selfcheck=True,
    )
    app.state.knowledge = StaticKnowledge(strong_report())
    events = chat(app, "商品问题", "selfcheck")
    assert not any(n == "sources" for n, d in events)
    with app.state.database.session() as db:
        row = db.scalar(select(LowConfidenceQuestion))
        assert row.entry_point == "self_check" and row.retrieved_chunks


def test_two_eval_runs_persist_once_each_and_keep_missing_scores(make_app):
    from types import SimpleNamespace

    from app.db.models import EvalRun
    from scripts.ch09 import persist_eval

    app = make_app(FakeChatModel())
    cases = [
        {
            "id": "x",
            "bucket": "A_policy",
            "section_groups": [["政策"]],
            "points": [],
            "should_refuse": False,
        }
    ]

    def manager(run_id, score):
        run = {
            "id": run_id,
            "status": "completed",
            "mode": "end_to_end",
            "snapshot": {
                "cases": cases,
                "config": {"llm_model": "fake"},
                "knowledge": [],
            },
            "knowledge_version": "test",
            "generation_total": 1,
        }
        storage = SimpleNamespace(
            get_run=lambda _: run,
            retrievals=lambda _: [
                {
                    "id": "x",
                    "strategy": "hybrid_rerank",
                    "hits": [{"section_path": "政策", "answer": "答案"}],
                }
            ],
            results=lambda _: [
                {
                    "id": "x",
                    "strategy": "hybrid_rerank",
                    "status": "completed",
                    "metrics": {"faithfulness": score},
                }
            ],
        )
        return SimpleNamespace(storage=storage)

    persist_eval(app.state.database, manager("one", 1.0), "one", "手动")
    persist_eval(app.state.database, manager("one", 1.0), "one", "手动")
    persist_eval(app.state.database, manager("two", 0.5), "two", "定时")
    with app.state.database.session() as db:
        rows = list(db.scalars(select(EvalRun).order_by(EvalRun.id)))
        assert len(rows) == 2
        assert (
            rows[1].metrics["faithfulness"]["value"]
            < rows[0].metrics["faithfulness"]["value"]
        )
        assert rows[1].metrics["correct_refusal"]["value"] is None
