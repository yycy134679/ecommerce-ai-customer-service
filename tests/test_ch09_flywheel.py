import asyncio

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.flywheel.confidence import WEIGHTS, calibrate, compute_evidence_confidence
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
    # 权重按产品定义固定；单条 0.8 的证据 = 0.4 + 0.067 + 0.16 + 0.1
    assert WEIGHTS == {"top1": 0.5, "valid_count": 0.2, "margin": 0.2, "key_clause": 0.1}
    assert one.score == 0.5 * 0.8 + 0.2 / 3 + 0.2 * 0.8 + 0.1
    assert one.signals["version"] == "ch09-linear-v2"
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
        assert data["confidence"]["dataset_version"] == "mewhelp-20261107"
        assert data["evaluation"]["dataset_version"] == "mewhelp-20261107"
        assert data["confidence"]["collection"] == app.state.settings.milvus_collection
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
        return Sufficiency(outcome="insufficient", reason="核心问题缺少证据", missing=["knowledge"], source_ids=[])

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
    from app.db.models import EvalRun
    from app.rag_eval.storage import RunStorage
    from app.rag_eval.trend import persist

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

    storage = RunStorage(app.state.settings.flywheel_dir / "eval-test")

    def save_run(run_id, score, triggered_by):
        run = {
            "id": run_id,
            "status": "completed",
            "mode": "end_to_end",
            "scope": "full",
            "updated_at": "2026-10-29T10:52:45+00:00",
            "triggered_by": triggered_by,
            "snapshot": {"cases": cases, "config": {"llm_model": "test"}, "knowledge": []},
            "knowledge_version": "test",
            "generation_total": 1,
        }
        storage.save_run(run)
        storage.save_retrieval(run_id, {"id": "x", "strategy": "hybrid_rerank",
                                        "hits": [{"section_path": "政策", "answer": "答案"}]})
        storage.save_result(run_id, {"id": "x", "strategy": "hybrid_rerank", "status": "completed",
                                     "metrics": {"faithfulness": score}})
        return run

    first = save_run("one", 1.0, "手动")
    second = save_run("two", 0.5, "定时")
    persist(app.state.database, storage, first)
    persist(app.state.database, storage, first)
    persist(app.state.database, storage, second)
    with app.state.database.session() as db:
        rows = list(db.scalars(select(EvalRun).order_by(EvalRun.id)))
        assert len(rows) == 2
        assert (
            rows[1].metrics["faithfulness"]["value"]
            < rows[0].metrics["faithfulness"]["value"]
        )
        assert rows[1].metrics["correct_refusal"]["value"] is None


class RecordingModel(GapModel):
    def __init__(self, result):
        super().__init__(result)
        self.payloads = []

    async def ainvoke(self, messages):
        import json

        self.payloads.append(json.loads(messages[-1].content))
        return self.result


class StubKnowledge:
    def search_with_scores(self, question):
        return [{"question": "运费标准", "answer": "满 99 元包邮", "score": 0.9}]


def test_suggested_answer_sees_pool_evidence_and_current_knowledge(make_app, tmp_path):
    app = make_app(
        FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.9}),
        flywheel_dir=tmp_path,
    )
    chat(app, "你好", "evidence")
    with app.state.database.session() as db:
        db.add(
            LowConfidenceQuestion(
                question="邮费多少",
                conversation_id="evidence",
                entry_point="retrieval_low_conf",
                reason="两条运费知识冲突",
                retrieved_chunks=[{"question": "运费", "answer": "未满 99 元收 10 元", "score": 0.02}],
            )
        )
        db.commit()
    model = RecordingModel(
        NormalizedGap(normalized_question="邮费是多少", ai_suggested_answer="满 99 元包邮")
    )
    stats = asyncio.run(
        process_pending(
            app.state.database, model, app.state.settings, knowledge=StubKnowledge()
        )
    )
    assert stats["created"] == 1
    evidence = model.payloads[0]["evidence"]
    assert evidence["reason"] == "两条运费知识冲突"
    assert evidence["snapshot"][0]["answer"] == "未满 99 元收 10 元"
    assert evidence["current_knowledge"][0]["answer"] == "满 99 元包邮"


def test_refresh_rewrites_only_unstarted_pending_gaps(make_app, tmp_path):
    from app.flywheel.service import SuggestedAnswer, refresh_suggestions

    app = make_app(FakeChatModel(), flywheel_dir=tmp_path)
    with app.state.database.session() as db:
        rows = [
            ReviewQueue(normalized_question="待审", ai_suggested_answer="未知"),
            ReviewQueue(
                normalized_question="发布中", ai_suggested_answer="旧", approved_answer="核准"
            ),
            ReviewQueue(normalized_question="已驳回", ai_suggested_answer="旧", review_status="驳回"),
        ]
        db.add_all(rows)
        db.commit()
        ids = [r.id for r in rows]
    model = RecordingModel(SuggestedAnswer(ai_suggested_answer="新答案"))
    stats = asyncio.run(
        refresh_suggestions(app.state.database, model, app.state.settings, StubKnowledge())
    )
    assert stats == {"refreshed": 1, "failed": 0}
    assert model.payloads[0]["current_knowledge"][0]["question"] == "运费标准"
    with app.state.database.session() as db:
        assert [db.get(ReviewQueue, i).ai_suggested_answer for i in ids] == ["新答案", "旧", "旧"]


def test_calibration_caps_false_refusal_rate_then_minimizes_false_positive():
    # 20 道可答题、5% 误拒上限允许挡掉 1 道；0.55 只挡掉 0.5 那一道，同时把 0.52 的应拒题拦下。
    samples = [{"score": 0.9, "should_refuse": False} for _ in range(19)] + [{"score": 0.5, "should_refuse": False}]
    samples += [{"score": s, "should_refuse": True} for s in (0.95, 0.52, 0.1, 0.1)]
    report = calibrate(samples, max_false_refusal_rate=0.05)
    assert report["selection"] == "min_fpr_under_frr_cap"
    assert 0.52 < report["recommended_threshold"] <= 0.9
    assert abs(report["training_false_refusal_rate"] - 0.05) < 1e-9
    # 0.95 的应拒题与可答题重叠，误拒上限内拦不住，留给自评。
    assert report["training_false_positive_rate"] == 0.25
    strict = calibrate(samples, max_false_refusal_rate=0.0)
    assert strict["recommended_threshold"] <= 0.5 and strict["training_false_refusal_rate"] == 0


def test_calibration_only_uses_gated_routes():
    from app.agent.workflow import ExitRoute
    from scripts.ch09 import GATED_ROUTES

    assert GATED_ROUTES == (ExitRoute.KNOWLEDGE.value, ExitRoute.REFUND.value)


def test_calibration_sample_follows_online_route():
    from types import SimpleNamespace

    from scripts.ch09 import online_sample

    class Workflow:
        def __init__(self, route, error=None):
            self.route, self.error, self.calls = route, error, []

        async def classify_intent(self, state):
            assert state["user_message"] == "问" and state["resolved_query"] == "问"
            return {"route": self.route, "intent": "测试"}

        async def force_knowledge_retrieval(self, state):
            self.calls.append("single")
            return {"retrieval_candidates": [{"score": 0.9, "is_key_clause": True}],
                    "retrieval_diagnostics": {"error": self.error}}

        async def retrieve_policy(self, state):
            self.calls.append("multi")
            return {"retrieval_candidates": [{"score": 0.9}], "retrieval_diagnostics": {},
                    "expanded_queries": ["扩写"]}

    settings = SimpleNamespace(rerank_min_score=0.05)
    case = {"id": "T", "query": "问", "should_refuse": False}
    knowledge = Workflow("知识类")
    assert asyncio.run(online_sample(knowledge, case, settings))["score"] > 0 and knowledge.calls == ["single"]
    refund = Workflow("退款售后")
    sample = asyncio.run(online_sample(refund, case, settings))
    assert refund.calls == ["multi"] and sample["queries"] == ["扩写"]
    script = Workflow("固定话术")
    assert asyncio.run(online_sample(script, case, settings))["score"] == 0 and script.calls == []
    try:
        asyncio.run(online_sample(Workflow("知识类", error="超时"), case, settings))
    except RuntimeError as exc:
        assert "超时" in str(exc)
    else:
        raise AssertionError("检索失败不能记成零分样本")

    class FallbackWorkflow(Workflow):
        async def classify_intent(self, state):
            return {"route": "固定话术", "intent": "其他",
                    "trace": {"intent_status": "fallback", "intent_error": "意图分类超时"}}

    try:
        asyncio.run(online_sample(FallbackWorkflow("固定话术"), case, settings))
    except RuntimeError as exc:
        assert "意图分类超时" in str(exc)
    else:
        raise AssertionError("意图分类回退不能记成固定话术零分")
