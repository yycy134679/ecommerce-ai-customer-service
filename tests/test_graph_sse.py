import asyncio
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion
from app.agent.runtime import project_actions
from app.agent.workflow import EVIDENCE_FALLBACK
from app.repositories.conversations import ensure_conversation
from app.tools.business import query_order
from tests.fakes import FakeChatModel
from tests.helpers import chat, message_rows, parse_sse, ticket_rows


class StaticKnowledge:
    def __init__(self, report, *, strategy="hybrid_rerank", error=None):
        self.report = report
        self.strategy = strategy
        self.error = error

    @property
    def score_type(self):
        return "Rerank" if self.strategy == "hybrid_rerank" else "Unknown"

    def search_with_diagnostics(self, keyword, category=None):
        if self.error:
            raise self.error
        return self.report

    def search_multi_with_diagnostics(self, keyword, queries):
        return self.search_with_diagnostics(keyword)


class FaqKnowledge:
    def __init__(self, hits):
        self.hits = [dict(item) for item in hits]
        self.queries = []

    def search(self, keyword, category=None):
        self.queries.append((keyword, category))
        return [dict(item) for item in self.hits]


def strong_report():
    return {
        "results": [
            {
                "id": 11,
                "score": 0.91,
                "eligible": True,
                "question": "退款多久到账？",
                "answer": "退款在 1 到 3 个工作日到账。",
                "category": "退款",
                "section_path": "售后政策 > 退款",
            }
        ],
        "diagnostics": {
            "best_score": 0.91,
            "batch_min_score": 0.05,
            "batch_eligible": True,
        },
    }


def weak_report():
    return {
        "results": [],
        "diagnostics": {
            "best_score": 0.01,
            "batch_min_score": 0.05,
            "batch_eligible": False,
        },
    }


def test_small_talk_uses_one_fixed_reply_without_agent_generation(make_app):
    model = FakeChatModel(
        structured_args={"intent": "闲聊", "confidence": 0.95},
        turns=[{"text": "不应作为闲聊回答"}],
    )
    app = make_app(model)

    events = chat(app, "你好", session_id="small-talk-session")

    assert [name for name, _ in events] == ["session", "token", "done"]
    assert "售后客服" in events[1][1]["content"]
    assert model.bind_calls == []
    assert message_rows(app, "small-talk-session") == [
        ("user", "你好", [], None),
        ("assistant", events[1][1]["content"], [], None),
    ]


def test_fixed_reply_trace_includes_intent_model_usage(make_app):
    model = FakeChatModel(
        structured_args={"intent": "闲聊", "confidence": 0.95},
        structured_usage={
            "input_tokens": 11,
            "output_tokens": 3,
            "total_tokens": 14,
        },
    )
    app = make_app(model)

    with TestClient(app) as client:
        state = client.portal.call(
            app.state.agent_runtime.run_turn,
            "fixed-usage",
            "你好",
        )

    assert state["agent_steps"] == 0
    assert state["token_usage"] == {
        "input_tokens": 11,
        "output_tokens": 3,
        "total_tokens": 14,
    }
    assert state["trace"]["token_usage"] == state["token_usage"]


def test_policy_forces_retrieval_and_sends_sources_before_first_token(make_app):
    model = FakeChatModel(
        structured_args={"intent": "退款退货", "confidence": 0.95},
        turns=[{"text": "退款会在 1 到 3 个工作日到账。[1]"}],
    )
    app = make_app(model)
    app.state.knowledge = StaticKnowledge(strong_report())

    with TestClient(app) as client:
        response = client.post(
            "/chat/stream",
            json={"message": "退款多久到账？", "session_id": "policy-session"},
        )
        events = parse_sse(response.text)
        state = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "policy-session"}},
        )

    names = [name for name, _ in events]
    assert names[0] == "session"
    progress = [(name, data) for name, data in events if name.startswith("progress_")]
    assert [(name, data["id"]) for name, data in progress] == [
        ("progress_start", "knowledge"), ("progress_end", "knowledge"),
        ("progress_start", "agent-1"), ("progress_end", "agent-1"),
    ]
    assert all(data["ok"] for name, data in progress if name == "progress_end")
    assert names.index("sources") < names.index("token")
    assert "".join(data["content"] for name, data in events if name == "token") == (
        "退款会在 1 到 3 个工作日到账。[1]"
    )
    sources = events[names.index("sources")][1]["sources"]
    assert sources[0]["id"] == 11
    assert state.values["trace"]["forced_rag"] is True
    assert state.values["trace"]["retrieval_strategy"] == "hybrid_rerank"
    assert state.values["trace"]["retrieval_best_score"] == 0.91


def test_weak_evidence_falls_back_without_sources_and_records_pool(make_app):
    model = FakeChatModel(structured_args={"intent": "退款退货", "confidence": 0.95})
    app = make_app(model)
    app.state.knowledge = StaticKnowledge(weak_report())

    events = chat(app, "退款政策到底怎样", session_id="weak-session")

    assert all(name != "sources" for name, _ in events)
    assert all(name != "actions" for name, _ in events)
    assert "没有足够可靠" in "".join(
        data["content"] for name, data in events if name == "token"
    )
    answer = "".join(data["content"] for name, data in events if name == "token")
    assert "转人工" not in answer
    assert "建工单" not in answer
    assert model.bind_calls == []
    with app.state.database.session() as session:
        rows = session.scalars(select(LowConfidenceQuestion)).all()
    assert len(rows) == 1
    assert rows[0].conversation_id == "weak-session"
    assert rows[0].entry_point == "retrieval_low_conf"


def test_agent_failure_after_strong_gate_does_not_publish_unused_sources(make_app):
    model = FakeChatModel(
        structured_args={"intent": "退款退货", "confidence": 0.95},
        turns=[{"fail": True}],
    )
    app = make_app(model)
    app.state.knowledge = StaticKnowledge(strong_report())

    events = chat(app, "退款多久到账？", session_id="gate-failure")

    assert [name for name, _ in events] == ["session", "progress_start", "progress_end", "progress_start", "error"]
    assert message_rows(app, "gate-failure") == []


def test_empty_agent_answer_falls_back_to_one_fixed_reply(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "  "}],
    )
    app = make_app(model)

    events = chat(app, "查一下订单", session_id="empty-answer")

    assert [name for name, _ in events] == [
        "session",
        "progress_start",
        "progress_end",
        "token",
        "done",
    ]
    assert events[3][1]["content"] == EVIDENCE_FALLBACK
    assert message_rows(app, "empty-answer") == [
        ("user", "查一下订单", [], None),
        ("assistant", EVIDENCE_FALLBACK, [], None),
    ]


def test_non_stream_agent_model_failure_raises_and_removes_checkpoint(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"fail": True}])
    app = make_app(model)

    with TestClient(app) as client:
        with pytest.raises(RuntimeError, match="fake upstream failure"):
            client.portal.call(
                app.state.agent_runtime.run_turn,
                "non-stream-model-failure",
                "这轮模型失败",
            )
        snapshot = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "non-stream-model-failure"}},
        )

    assert snapshot.values == {}
    assert message_rows(app, "non-stream-model-failure") == []


def test_business_faq_preamble_precedes_sources_and_sources_precede_final_answer(make_app):
    hits = [
        {
            "id": 21,
            "question": "MH-W40 滤芯多久更换？",
            "answer": "建议每 2 到 3 个月更换一次。",
            "category": "商品维护",
            "section_path": "MH-W40 > 滤芯",
        },
        {
            "id": 22,
            "question": "MH-W40 滤芯怎么安装？",
            "answer": "打开后盖，对准卡槽装入滤芯。",
            "category": "商品维护",
            "section_path": "MH-W40 > 滤芯",
        },
    ]
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "text": "我先查一下滤芯资料。",
                "tool_calls": [
                    {
                        "id": "faq-1",
                        "name": "query_faq",
                        "args": {"keyword": "滤芯多久更换"},
                    }
                ],
            },
            {
                "tool_calls": [
                    {
                        "id": "faq-2",
                        "name": "query_faq",
                        "args": {"keyword": "滤芯安装"},
                    }
                ]
            },
            {"text": "滤芯建议每 2 到 3 个月更换一次。[1] 安装时对准卡槽装入。[2]"},
        ],
    )
    app = make_app(model)
    app.state.knowledge = FaqKnowledge(hits)

    with TestClient(app) as client:
        response = client.post(
            "/chat/stream",
            json={
                "message": "MH-W40 的滤芯怎么更换和安装？",
                "session_id": "business-faq",
            },
        )
        events = parse_sse(response.text)
        snapshot = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "business-faq"}},
        )

    names = [name for name, _ in events]
    # 工具前言先于 FAQ 查询结果与 sources 发出；后续正文使用来源时来源已公布。
    first_token = names.index("token")
    sources_index = names.index("sources")
    assert first_token < sources_index
    assert "".join(
        data["content"] for name, data in events[:sources_index] if name == "token"
    ) == "我先查一下滤芯资料。"
    assert "".join(
        data["content"] for name, data in events if name == "token"
    ) == "我先查一下滤芯资料。滤芯建议每 2 到 3 个月更换一次。[1] 安装时对准卡槽装入。[2]"
    sources = events[sources_index][1]["sources"]
    assert [(item["id"], item["citation"]) for item in sources] == [
        (21, 1),
        (22, 2),
    ]
    assert snapshot.values["sources"] == sources
    tool_messages = [
        message
        for message in snapshot.values["messages"]
        if message.type == "tool"
    ]
    assert len(tool_messages) == 2
    assert all('"citation": 1' in item.content for item in tool_messages)
    assert all('"citation": 2' in item.content for item in tool_messages)


def test_ticket_preview_publishes_pending_sources_before_interrupt(make_app):
    hits = [
        {
            "id": 31,
            "question": "MH-W40 滤芯多久更换？",
            "answer": "建议每 2 到 3 个月更换一次。",
            "category": "商品维护",
            "section_path": "MH-W40 > 滤芯",
        }
    ]
    model = FakeChatModel(
        structured_args={"intent": "人工", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {"id": "faq", "name": "query_faq", "args": {"keyword": "滤芯多久更换"}}
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "ticket",
                        "name": "create_ticket",
                        "args": {"ticket_type": "咨询", "description": "滤芯更换问题"},
                    }
                ]
            },
            {"text": "工单预览已取消，滤芯建议每 2 到 3 个月更换一次。[1]"},
        ],
    )
    app = make_app(model)
    app.state.knowledge = FaqKnowledge(hits)

    with TestClient(app) as client:
        paused = parse_sse(
            client.post(
                "/chat/stream",
                json={
                    "message": "滤芯多久更换，帮我建个工单",
                    "session_id": "pause-sources",
                },
            ).text
        )
        paused_names = [name for name, _ in paused]
        preview = paused[-1][1]
        assert preview["kind"] == "confirm_ticket"
        assert paused_names[-1] == "interrupt"
        assert paused_names.index("sources") < paused_names.index("interrupt")
        assert "done" not in paused_names
        assert not [data for name, data in paused if name == "token"]
        assert message_rows(app, "pause-sources") == []

        resumed = parse_sse(
            client.post(
                "/api/actions/resume",
                json={
                    "session_id": "pause-sources",
                    "confirmed": False,
                    "confirmation_id": preview["confirmation_id"],
                },
            ).text
        )

    resumed_names = [name for name, _ in resumed]
    resumed_text = "".join(
        data["content"] for name, data in resumed if name == "token"
    )
    assert resumed_names[-1] == "done"
    assert resumed_names.index("sources") < resumed_names.index("token")
    assert resumed_text == "工单预览已取消，滤芯建议每 2 到 3 个月更换一次。[1]"
    rows = message_rows(app, "pause-sources")
    assert [row[0] for row in rows] == [
        "user",
        "assistant",
        "assistant",
        "assistant",
    ]
    assert rows[-1][1] == resumed_text
    assert ticket_rows(app) == []


def test_ticket_resume_keeps_preamble_and_sources_without_resending(make_app):
    hits = [
        {
            "id": 31,
            "question": "MH-W40 滤芯多久更换？",
            "answer": "建议每 2 到 3 个月更换一次。",
            "category": "商品维护",
            "section_path": "MH-W40 > 滤芯",
        }
    ]
    model = FakeChatModel(
        structured_args={"intent": "人工", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {"id": "faq", "name": "query_faq", "args": {"keyword": "滤芯多久更换"}}
                ]
            },
            {
                "text": "我先整理来源，再为您建单。",
                "tool_calls": [
                    {
                        "id": "ticket",
                        "name": "create_ticket",
                        "args": {"ticket_type": "咨询", "description": "滤芯更换问题"},
                    }
                ],
            },
            {"text": "工单已创建，请保留工单号。"},
        ],
    )
    app = make_app(model)
    app.state.knowledge = FaqKnowledge(hits)

    with TestClient(app) as client:
        paused = parse_sse(
            client.post(
                "/chat/stream",
                json={
                    "message": "滤芯多久更换，帮我建个工单",
                    "session_id": "pause-preamble",
                },
            ).text
        )
        paused_names = [name for name, _ in paused]
        preview = paused[-1][1]
        paused_text = "".join(
            data["content"] for name, data in paused if name == "token"
        )
        assert paused_names[-1] == "interrupt"
        assert paused_names.index("sources") < paused_names.index("token")
        assert paused_text == "我先整理来源，再为您建单。"
        assert message_rows(app, "pause-preamble") == []

        resumed = parse_sse(
            client.post(
                "/api/actions/resume",
                json={
                    "session_id": "pause-preamble",
                    "confirmed": True,
                    "confirmation_id": preview["confirmation_id"],
                },
            ).text
        )

    resumed_names = [name for name, _ in resumed]
    resumed_text = "".join(
        data["content"] for name, data in resumed if name == "token"
    )
    ticket_no = ticket_rows(app)[0].ticket_no
    assert resumed_names[-1] == "done"
    assert resumed_names.index("sources") < resumed_names.index("token")
    assert resumed_text == f"工单已创建，请保留工单号。\n工单号：{ticket_no}。"
    assert "我先整理来源" not in resumed_text
    rows = message_rows(app, "pause-preamble")
    assistant_rows = [row[1] for row in rows if row[0] == "assistant"]
    assert "".join(assistant_rows) == paused_text + resumed_text
    assert (paused_text + resumed_text).count("我先整理来源，再为您建单。") == 1
    assert rows[-1][1] == resumed_text


def test_business_order_uses_two_tool_rounds_in_dependency_order(make_app):
    tracking_no = query_order.invoke({"order_id": "1001"})["tracking_no"]
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {
                "text": "我先查订单。",
                "tool_calls": [
                    {"id": "order", "name": "query_order", "args": {"order_id": "1001"}}
                ],
            },
            {
                "tool_calls": [
                    {
                        "id": "logistics",
                        "name": "query_logistics",
                        "args": {"tracking_no": tracking_no},
                    }
                ]
            },
            {"text": "订单 1001 正在运输中。"},
        ],
    )
    app = make_app(model)

    events = chat(app, "订单 1001 的物流到哪了", session_id="order-session")

    starts = [data for name, data in events if name == "tool_start"]
    assert [item["name"] for item in starts] == ["query_order", "query_logistics"]
    assert len([data for name, data in events if name == "tool_end"]) == 2
    text = "".join(data["content"] for name, data in events if name == "token")
    assert text == "我先查订单。订单 1001 正在运输中。"
    assert text.count("我先查订单。") == 1
    assert events[-1][0] == "done"
    rows = message_rows(app, "order-session")
    assert [row[0] for row in rows] == [
        "user",
        "assistant",
        "assistant",
        "assistant",
    ]
    assert [row[1] for row in rows] == [
        "订单 1001 的物流到哪了",
        "我先查订单。",
        "",
        "订单 1001 正在运输中。",
    ]
    assert rows[1][2][0]["name"] == "query_order"
    assert rows[2][2][0]["name"] == "query_logistics"


def test_complaint_emits_two_actions_after_token_and_writes_no_ticket(make_app):
    model = FakeChatModel(structured_args={"intent": "投诉", "confidence": 0.95})
    app = make_app(model)

    events = chat(app, "我要投诉这次售后", session_id="complaint-session")

    assert [name for name, _ in events] == ["session", "token", "actions", "done"]
    assert events[-2][1] == {
        "items": [{"type": "transfer_human"}, {"type": "create_ticket"}]
    }
    assert model.bind_calls == []
    assert ticket_rows(app) == []


def test_agent_action_suggestions_are_projected_without_labels_or_ticket_writes(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "actions",
                        "name": "suggest_actions",
                        "args": {"actions": ["create_ticket", "transfer_human"]},
                    }
                ]
            },
            {"text": "可以帮你转人工演示或建工单，你选一个即可。"},
        ],
    )
    app = make_app(model)

    events = chat(app, "这个问题需要找人处理", session_id="agent-action-session")

    actions = next(data for name, data in events if name == "actions")
    assert actions == {
        "items": [{"type": "transfer_human"}, {"type": "create_ticket"}]
    }
    assert events[-1][0] == "done"
    names = [name for name, _ in events]
    assert names.index("actions") > max(
        index for index, name in enumerate(names) if name == "token"
    )
    assert names.index("actions") < names.index("done")
    assert ticket_rows(app) == []
    assert all("create_ticket" in call["names"] for call in model.bind_calls)
    assert "suggest_actions" in model.bind_calls[0]["names"]


def test_sse_tokens_include_tool_preamble_but_exclude_classification_and_arguments(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {
                "text": "我先查订单。",
                "tool_calls": [
                    {
                        "id": "order",
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                    }
                ],
            },
            {"text": "订单状态已经查到。"},
        ],
    )
    app = make_app(model)

    events = chat(app, "订单 1001 到哪了", session_id="token-filter-session")

    text = "".join(data["content"] for name, data in events if name == "token")
    assert text == "我先查订单。订单状态已经查到。"
    assert text.count("我先查订单。") == 1
    for leaked in ('"intent"', '"confidence"', "query_order", '{"order_id"', '"order_id"'):
        assert leaked not in text
    rows = message_rows(app, "token-filter-session")
    assert rows[1][1] == "我先查订单。"
    assert rows[1][2][0]["name"] == "query_order"
    assert rows[1][2][0]["args"] == {"order_id": "1001"}
    assert rows[2][1] == "订单状态已经查到。"


def test_create_ticket_endpoint_writes_one_ticket_without_changing_conversation(make_app):
    app = make_app(FakeChatModel())
    ensure_conversation(app.state.database, "ticket-endpoint")

    with TestClient(app) as client:
        response = client.post(
            "/api/actions/create-ticket",
            json={
                "session_id": "ticket-endpoint",
                "ticket_type": "仅退款",
                "description": "顾客在页面填写退款问题",
            },
        )

    assert response.status_code == 200
    assert response.json()["ticket_no"].startswith("TK")
    rows = ticket_rows(app)
    assert len(rows) == 1
    assert rows[0].description == "顾客在页面填写退款问题"
    assert rows[0].conversation_id == "ticket-endpoint"
    assert rows[0].ticket_type == "仅退款"
    with app.state.database.session() as session:
        from app.db.models import Conversation

        assert session.get(Conversation, "ticket-endpoint").status == "进行中"


def test_create_ticket_endpoint_validates_enum_text_and_missing_session(make_app):
    app = make_app(FakeChatModel())
    ensure_conversation(app.state.database, "ticket-errors")

    with TestClient(app) as client:
        invalid_type = client.post(
            "/api/actions/create-ticket",
            json={
                "session_id": "ticket-errors",
                "ticket_type": "退款",
                "description": "问题",
            },
        )
        blank_description = client.post(
            "/api/actions/create-ticket",
            json={
                "session_id": "ticket-errors",
                "ticket_type": "咨询",
                "description": "   ",
            },
        )
        too_long = client.post(
            "/api/actions/create-ticket",
            json={
                "session_id": "ticket-errors",
                "ticket_type": "咨询",
                "description": "x" * 501,
            },
        )
        missing_session = client.post(
            "/api/actions/create-ticket",
            json={
                "session_id": "missing-session",
                "ticket_type": "咨询",
                "description": "问题",
            },
        )

    assert invalid_type.status_code == 422
    assert blank_description.status_code == 422
    assert too_long.status_code == 422
    assert missing_session.status_code == 404
    assert ticket_rows(app) == []


def test_audit_failure_cleans_checkpoint_and_next_turn_has_no_failed_text(
    make_app, monkeypatch
):
    from app.agent import workflow

    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[{"text": "第一轮失败回答"}],
    )
    app = make_app(model)

    def fail_audit(*args, **kwargs):
        raise RuntimeError("模拟审计失败")

    original = workflow.write_successful_turn_audit
    monkeypatch.setattr(workflow, "write_successful_turn_audit", fail_audit)
    failed = chat(app, "第一轮失败问题", session_id="audit-failure")
    failed_names = [name for name, _ in failed]
    assert failed_names[-1] == "error"
    assert failed_names.count("error") == 1
    assert all(name not in {"done", "actions"} for name in failed_names)
    # 审计失败前的正文已经发送，终止事件之后不再追加文字。
    assert "".join(
        data["content"] for name, data in failed if name == "token"
    ) == "第一轮失败回答"
    assert message_rows(app, "audit-failure") == []

    monkeypatch.setattr(workflow, "write_successful_turn_audit", original)
    model.turns = [{"text": "第二轮正常回答"}]
    recovered = chat(app, "第二轮正常问题", session_id="audit-failure")

    assert recovered[-1][0] == "done"
    assert message_rows(app, "audit-failure") == [
        ("user", "第二轮正常问题", [], None),
        ("assistant", "第二轮正常回答", [], None),
    ]
    sent = "\n".join(message.content for message in model.seen[-1])
    assert "第一轮失败问题" not in sent
    assert "第一轮失败回答" not in sent


def test_non_stream_failure_cleans_checkpoint_and_retry_succeeds(make_app, monkeypatch):
    from app.agent import workflow

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "不应该写入的失败回答"}],
    )
    app = make_app(model)

    def fail_audit(*args, **kwargs):
        raise RuntimeError("模拟非流式审计失败")

    original = workflow.write_successful_turn_audit
    monkeypatch.setattr(workflow, "write_successful_turn_audit", fail_audit)
    with TestClient(app) as client:
        with pytest.raises(RuntimeError, match="模拟非流式审计失败"):
            client.portal.call(
                app.state.agent_runtime.run_turn,
                "non-stream-failure",
                "失败问题",
            )
        snapshot = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "non-stream-failure"}},
        )
    assert snapshot.values == {}
    assert message_rows(app, "non-stream-failure") == []

    monkeypatch.setattr(workflow, "write_successful_turn_audit", original)
    model.turns = [{"text": "恢复后的回答"}]
    with TestClient(app) as client:
        state = client.portal.call(
            app.state.agent_runtime.run_turn,
            "non-stream-failure",
            "恢复问题",
        )
    assert [message.content for message in state["messages"]] == [
        "恢复问题",
        "恢复后的回答",
    ]


def test_client_disconnect_removes_unfinished_checkpoint(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[{"text": "这段回答尚未正常结束"}],
    )
    app = make_app(model)

    with TestClient(app) as client:
        async def abort_after_token():
            stream = app.state.agent_runtime.stream_turn(
                "disconnect-session", "断开连接的问题"
            )
            seen = []
            async for event in stream:
                seen.append(event)
                if event.name == "token":
                    break
            await stream.aclose()
            snapshot = await app.state.agent_runtime.graph.aget_state(
                {"configurable": {"thread_id": "disconnect-session"}}
            )
            return seen, snapshot

        seen, snapshot = client.portal.call(abort_after_token)

    # 正文在模型流结束前到达；客户端断开后不再收到 progress_end、done 或 error。
    assert [event.name for event in seen] == ["session", "progress_start", "token"]
    assert seen[-1].data["content"] == "这"
    assert snapshot.values == {}
    assert message_rows(app, "disconnect-session") == []


def test_cancelled_stream_removes_unfinished_checkpoint(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[{"text": "这段回答尚未正常结束"}],
    )
    app = make_app(model)

    with TestClient(app) as client:
        async def cancel_after_token():
            seen = []
            current = asyncio.current_task()
            async for event in app.state.agent_runtime.stream_turn(
                "cancelled-session", "断开连接的问题"
            ):
                seen.append(event)
                if event.name == "token":
                    current.cancel()
            return seen

        async def run():
            consumer = asyncio.create_task(cancel_after_token())
            with pytest.raises(asyncio.CancelledError):
                await consumer
            return await app.state.agent_runtime.graph.aget_state(
                {"configurable": {"thread_id": "cancelled-session"}}
            )

        snapshot = client.portal.call(run)

    assert snapshot.values == {}
    assert message_rows(app, "cancelled-session") == []


def test_same_conversation_runs_serial_and_second_turn_sees_first_answer(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {"text": "第一轮回答", "delay": 0.2},
            {"text": "第二轮回答", "delay": 0.1},
        ],
    )
    app = make_app(model)

    with TestClient(app) as client:
        async def run_both():
            started = time.monotonic()
            first, second = await asyncio.gather(
                app.state.agent_runtime.run_turn("serial-session", "第一轮问题"),
                app.state.agent_runtime.run_turn("serial-session", "第二轮问题"),
            )
            return first, second, time.monotonic() - started

        first, second, elapsed = client.portal.call(run_both)

    assert elapsed >= 0.28
    assert [message.content for message in first["messages"]][-2:] == [
        "第一轮问题",
        "第一轮回答",
    ]
    second_contents = [message.content for message in second["messages"]]
    assert second_contents == [
        "第一轮问题",
        "第一轮回答",
        "第二轮问题",
        "第二轮回答",
    ]
    second_model_input = "\n".join(message.content for message in model.seen[-1])
    assert "第一轮回答" in second_model_input


def test_different_conversations_run_in_parallel(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[{"text": "A 回答", "delay": 0.6}, {"text": "B 回答", "delay": 0.6}],
    )
    app = make_app(model)

    with TestClient(app) as client:
        async def run_both():
            started = time.monotonic()
            await asyncio.gather(
                app.state.agent_runtime.run_turn("parallel-a", "A 问题"),
                app.state.agent_runtime.run_turn("parallel-b", "B 问题"),
            )
            return time.monotonic() - started

        elapsed = client.portal.call(run_both)

    # 串行至少 1.2 秒；上限留 0.4 秒给 CI 机器的图调度开销（曾实测约 0.23 秒）。
    assert 0.55 <= elapsed < 1.0


def test_step_limit_fallback_appends_after_streamed_preamble_without_dangling_call(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {
                "text": "先查一下订单。",
                "tool_calls": [
                    {"id": "limit", "name": "query_order", "args": {"order_id": "1001"}}
                ],
            },
            {"text": "下一轮已经恢复。"},
        ],
    )
    app = make_app(model, agent_max_steps=1)

    with TestClient(app) as client:
        first = client.portal.call(
            app.state.agent_runtime.run_turn, "limit-session", "第一轮"
        )
        second = client.portal.call(
            app.state.agent_runtime.run_turn, "limit-session", "第二轮"
        )

    first_assistants = [
        message for message in first["messages"] if message.type == "ai"
    ]
    assert all(not message.tool_calls for message in first_assistants)
    assert [message.content for message in first_assistants] == [
        "先查一下订单。",
        EVIDENCE_FALLBACK,
    ]
    assert first["final_answer"] == EVIDENCE_FALLBACK
    assert [message.type for message in first["messages"]] == ["human", "ai", "ai"]
    assert second["messages"][-1].content == "下一轮已经恢复。"
    assert [row[0] for row in message_rows(app, "limit-session")] == [
        "user",
        "assistant",
        "assistant",
        "user",
        "assistant",
    ]
    assert [row[1] for row in message_rows(app, "limit-session")] == [
        "第一轮",
        "先查一下订单。",
        EVIDENCE_FALLBACK,
        "第二轮",
        "下一轮已经恢复。",
    ]


def test_non_stream_trace_has_agent_metrics_tools_usage_and_audit(make_app):
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        structured_usage={
            "input_tokens": 5,
            "output_tokens": 1,
            "total_tokens": 6,
        },
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "actions",
                        "name": "suggest_actions",
                        "args": {"actions": ["transfer_human"]},
                    }
                ],
                "usage_metadata": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
            },
            {
                "text": "可以帮你转人工演示。",
                "usage_metadata": {
                    "input_tokens": 20,
                    "output_tokens": 5,
                    "total_tokens": 25,
                },
            },
        ],
    )
    app = make_app(model)

    with TestClient(app) as client:
        state = client.portal.call(
            app.state.agent_runtime.run_turn,
            "trace-metrics",
            "帮我转人工",
        )

    trace = state["trace"]
    assert trace["intent"] == "物流"
    assert trace["route"] == "业务数据类"
    assert trace["forced_rag"] is False
    assert trace["retrieval_strategy"] is None
    assert trace["evidence_gate"] == {"applied": False, "passed": None}
    assert trace["agent_steps"] == 2
    assert trace["agent_tools"][0]["name"] == "suggest_actions"
    assert trace["token_usage"] == {
        "input_tokens": 35,
        "output_tokens": 8,
        "total_tokens": 43,
    }
    assert trace["action_suggestions"] == [
        {"type": "transfer_human", "label": "转人工演示"}
    ]
    assert trace["stop_reason"] == "agent_answered"
    assert trace["audit"]["written"] is True


def test_action_projection_deduplicates_and_keeps_fixed_order():
    assert project_actions(
        [
            {"type": "create_ticket", "label": "建工单"},
            {"type": "transfer_human", "label": "转人工"},
            {"type": "create_ticket"},
            {"type": "unknown"},
        ]
    ) == [{"type": "transfer_human"}, {"type": "create_ticket"}]
