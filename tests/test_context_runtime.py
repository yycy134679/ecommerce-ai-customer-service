"""通过聊天入口检查三层上下文，不读取模块内部实现。"""
import json
import logging

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from sqlalchemy import select

from app.db.models import Conversation, Message
from tests.fakes import FakeChatModel
from tests.helpers import parse_sse


def send(client, text, sid="context-session"):
    response = client.post("/chat/stream", json={"message": text, "session_id": sid})
    events = parse_sse(response.text)
    assert events[-1][0] == "done", events
    return events


def test_static_system_and_turn_data_follow_current_user(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95},
                          turns=[{"text": "回答一"}, {"text": "回答二"}])
    app = make_app(model)
    with TestClient(app) as client:
        send(client, "订单1001")
        send(client, "查一下订单1002")
        snapshot = client.portal.call(app.state.agent_runtime.graph.aget_state,
                                      {"configurable": {"thread_id": "context-session"}})
    assert model.seen[0][0].content == model.seen[1][0].content
    for messages, question in zip(model.seen, ["订单1001", "查一下订单1002"]):
        assert sum(isinstance(item, SystemMessage) for item in messages) == 1
        index = next(i for i, item in enumerate(messages) if item.content == question)
        assert "数据" in messages[index + 1].content
        assert question in messages[index + 1].content
    users = [item for item in snapshot.values["messages"] if isinstance(item, HumanMessage)]
    assert all(item.additional_kwargs.get("db_id") for item in users)
    assert len(snapshot.values["messages"]) == 4


def test_default_twenty_turns_retain_original_history(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95},
                          turns=[{"text": f"第{i}次回答"} for i in range(20)])
    app = make_app(model)
    with TestClient(app) as client:
        for i in range(20):
            send(client, f"第{i}次问题，订单1001")
        with app.state.database.session() as session:
            row = session.get(Conversation, "context-session")
            assert not row.summary_upto_msg_id
            assert not row.layer1_from_msg_id
    contents = [item.content for item in model.seen[-1]]
    assert "第0次问题，订单1001" in contents
    assert "第0次回答" in contents


def summary_rows(app):
    from app.db.models import ConversationSummary
    with app.state.database.session() as session:
        rows = session.scalars(select(ConversationSummary).order_by(ConversationSummary.seq)).all()
        return [(row.seq, row.content, row.from_msg_id, row.upto_msg_id) for row in rows]


def test_summary_cascade_keeps_raw_messages_and_injects_summary(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95},
                          turns=[{"text": "已记录商品破损，等待处理。" * 30} for _ in range(6)])
    app = make_app(model, context_window_max_tokens=650, layer1_ratio=.9)
    summary = FakeChatModel(turns=[{"text": '{"summary":"订单1001的猫粮破损，顾客要求补发，尚未解决。"}'} for _ in range(6)])
    app.state.summary_model = summary
    with TestClient(app) as client:
        send(client, "订单1001的猫粮破损，我要补发")
        send(client, "还没补发，请确认订单1001")
        client.portal.call(app.state.agent_runtime.wait_for_summaries)
        stored = summary_rows(app)
        assert stored and stored[0][0] == 1
        first_summary = stored[0][1]
        send(client, "最开始那个订单呢？")
        assert first_summary in model.seen[-1][-1].content
        assert any("早前对话摘要" in str(batch[-1].content) for batch in model.structured_seen)
        with app.state.database.session() as session:
            rows = session.scalars(select(Message).order_by(Message.id)).all()
            assert "已记录商品破损，等待处理。" * 30 in [row.content for row in rows]
            assert not any(row.role == "tool" for row in rows)
        assert all(len([m for m in batch if isinstance(m, SystemMessage)]) == 1 for batch in model.seen)


def test_bad_summary_json_does_not_advance_anchor(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95},
                          turns=[{"text": "回答" * 200} for _ in range(2)])
    app = make_app(model, context_window_max_tokens=500, layer1_ratio=.9)
    secret = "MODEL_OUTPUT_MUST_NOT_ENTER_LOG"
    app.state.summary_model = FakeChatModel(turns=[
        {"text": json.dumps({"summary": 123, "contract": secret}, ensure_ascii=False)}
    ])
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logging.getLogger("app").addHandler(handler)
    try:
        with TestClient(app) as client:
            send(client, "订单1001查询")
            send(client, "继续查询")
            client.portal.call(app.state.agent_runtime.wait_for_summaries)
            assert summary_rows(app) == []
            with app.state.database.session() as session:
                conversation = session.get(Conversation, "context-session")
                assert not conversation.summary_upto_msg_id
                assert conversation.layer1_from_msg_id
    finally:
        logging.getLogger("app").removeHandler(handler)
    failures = [line for line in records if "summary failed" in line]
    assert failures
    assert "ValidationError" in failures[-1]
    assert "valid string" in failures[-1]
    assert secret not in "\n".join(records)


def test_tools_remain_in_checkpoint_but_not_audit_and_rebuild_is_safe(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95}, turns=[
        {"tool_calls": [{"name": "query_order", "args": {"order_id": "1001"}, "id": "order-call"}]},
        {"text": "已查询订单1001"}, {"text": "继续查询订单"},
    ])
    app = make_app(model)
    with TestClient(app) as client:
        send(client, "查订单1001")
        snapshot = client.portal.call(app.state.agent_runtime.graph.aget_state,
                                      {"configurable": {"thread_id": "context-session"}})
        assert any(isinstance(item, ToolMessage) for item in snapshot.values["messages"])
        with app.state.database.session() as session:
            rows = session.scalars(select(Message).order_by(Message.id)).all()
            assert all(row.role != "tool" for row in rows)
            assert any(row.tool_calls for row in rows)
        client.portal.call(app.state.agent_runtime.checkpointer.adelete_thread, "context-session")
        send(client, "继续看订单")
    assert all(not getattr(item, "tool_calls", []) for item in model.seen[-1])
    assert all(not isinstance(item, ToolMessage) for item in model.seen[-1])
    assert any(item.additional_kwargs.get("db_id") for item in model.seen[-1] if isinstance(item, HumanMessage))


def test_summary_runs_in_background_and_repeated_trigger_is_skipped(make_app):
    import asyncio

    release = asyncio.Event()

    class BlockedSummary(FakeChatModel):
        async def _agenerate(self, messages, **kwargs):
            await release.wait()
            return self._generate(messages)

    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95},
                          turns=[{"text": "订单处理中" * 60} for _ in range(4)])
    app = make_app(model, context_window_max_tokens=500, layer1_ratio=.9)
    slow = BlockedSummary(turns=[{"text": '{"summary":"订单1001等待处理。"}'}])
    app.state.summary_model = slow
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture()
    logging.getLogger("app").addHandler(handler)
    try:
        with TestClient(app) as client:
            for i in range(3):
                send(client, f"订单1001第{i}次查询")
            assert not slow.seen  # done 已收到，摘要模型仍在等待。
            assert any("summary skipped" in line for line in records)
            client.portal.call(release.set)
            client.portal.call(app.state.agent_runtime.wait_for_summaries)
            assert len(slow.seen) == 1
            assert any("summary done 第1段" in line for line in records)
    finally:
        logging.getLogger("app").removeHandler(handler)


def test_summary_segments_append_and_only_latest_three_are_injected(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95},
                          turns=[{"text": "订单等待处理，问题仍未解决。" * 45} for _ in range(10)])
    app = make_app(model, context_window_max_tokens=500, layer1_ratio=.9)
    summaries = [f"第{i}段梗概：订单100{i}等待补发，问题尚未解决。" for i in range(1, 10)]
    summary = FakeChatModel(turns=[{"text": json.dumps({"summary": item}, ensure_ascii=False)} for item in summaries])
    app.state.summary_model = summary
    with TestClient(app) as client:
        for i in range(5):
            send(client, f"订单100{i + 1}要求补发")
            client.portal.call(app.state.agent_runtime.wait_for_summaries)
        stored = summary_rows(app)
        assert len(stored) >= 4
        assert stored[0][1] == summaries[0]
        assert summaries[0] in summary.seen[1][-1].content  # 旧梗概作背景。
        send(client, "继续查询订单")
        context = model.seen[-1][-1].content
        assert summaries[0] not in context
        for _, content, _, _ in stored[-3:]:
            assert content in context
        assert all(stored[i][3] < stored[i + 1][2] for i in range(len(stored) - 1))


def test_resume_finishes_with_layer_settlement_and_summary(make_app):
    from tests.test_refund_flow import PolicyKnowledge, refund_model

    model = refund_model(turns=[{"text": "尚未发货可申请退款。[1]" + "请保留商品。" * 100} for _ in range(2)])
    model.coreference_queue = [
        {"resolved_query": "我要退款", "order_id": None, "about_specific_order": True},
        {"resolved_query": "继续退款", "order_id": None, "about_specific_order": True},
    ]
    app = make_app(model, context_window_max_tokens=500, layer1_ratio=.9)
    app.state.knowledge = PolicyKnowledge()
    app.state.summary_model = FakeChatModel(turns=[{"text": '{"summary":"顾客要求退款，尚未完成申请。"}'}])
    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "我要退款", "session_id": "context-session"})
        events = parse_sse(response.text)
        assert events[-1][0] == "interrupt"
        order = events[-1][1]["orders"][0]["order_id"]
        resumed = client.post("/api/actions/resume", json={"session_id": "context-session", "order_id": order})
        assert parse_sse(resumed.text)[-1][0] == "done"
        # 同一笔退款再次追问时沿用已确认订单，不再重复选单。
        response = client.post("/chat/stream", json={"message": "继续退款", "session_id": "context-session"})
        assert parse_sse(response.text)[-1][0] == "done"
        client.portal.call(app.state.agent_runtime.wait_for_summaries)
        assert summary_rows(app)


def test_resume_settlement_uses_latest_database_anchor_during_summary(make_app):
    import asyncio

    from tests.test_refund_flow import PolicyKnowledge, coref

    summary_started = asyncio.Event()
    summary_release = asyncio.Event()

    class BlockingSummary(FakeChatModel):
        async def _agenerate(self, messages, **kwargs):
            summary_started.set()
            await summary_release.wait()
            return self._generate(messages)

    model = FakeChatModel(
        coreference_queue=[
            coref("查询订单1001", specific=False),
            coref("继续查询订单1001", specific=False),
            coref("我要退款", specific=True),
        ],
        structured_queue=[
            {"intent": "订单", "confidence": 0.95},
            {"intent": "订单", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
        ],
        turns=[
            {"text": "第一轮订单处理结果。" * 80},
            {"text": "第二轮订单处理结果。" * 80},
            {"tool_calls": [{
                "name": "suggest_actions",
                "args": {"actions": ["refund_form"]},
                "id": "refund-action",
            }]},
            {"text": "这单可以申请退款。[1]"},
        ],
    )
    app = make_app(
        model,
        context_window_max_tokens=300,
        layer1_ratio=0.8,
        layer2_reply_keep_chars=100,
    )
    app.state.knowledge = PolicyKnowledge()
    app.state.summary_model = BlockingSummary(
        turns=[
            {"text": '{"summary":"订单1001等待处理。"}'},
            {"text": '{"summary":"顾客要求退款，尚未完成申请。"}'},
        ]
    )

    with TestClient(app) as client:
        send(client, "查询订单1001")
        send(client, "继续查询订单1001")
        client.portal.call(summary_started.wait)

        paused = client.post(
            "/chat/stream",
            json={"message": "我要退款", "session_id": "context-session"},
        )
        paused_events = parse_sse(paused.text)
        assert paused_events[-1][0] == "interrupt"
        client.portal.call(summary_release.set)
        client.portal.call(app.state.agent_runtime.wait_for_summaries)
        first = summary_rows(app)
        assert len(first) == 1

        chosen = paused_events[-1][1]["orders"][0]["order_id"]
        resumed = client.post(
            "/api/actions/resume",
            json={"session_id": "context-session", "order_id": chosen},
        )
        assert parse_sse(resumed.text)[-1][0] == "done"
        client.portal.call(app.state.agent_runtime.wait_for_summaries)

    stored = summary_rows(app)
    assert len(stored) == 2
    assert stored[0][2] == 1 and stored[0][3] == 2
    assert stored[1][2] > stored[0][3]


def test_layer_two_preserves_calls_small_results_and_stable_prefix(make_app):
    first_answer = "原始长回答。" * 220
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .95}, turns=[
        {"tool_calls": [
            {"name": "query_order", "args": {"order_id": "1001"}, "id": "large-order"},
            {"name": "suggest_actions", "args": {"actions": ["transfer_human"]}, "id": "small-action"},
        ]},
        {"text": first_answer}, {"text": "继续等待"}, {"text": "第三次回答"}, {"text": "第四次回答"},
    ])
    app = make_app(model, context_window_max_tokens=2000, layer1_ratio=.5, layer2_tool_keep_tokens=200)
    with TestClient(app) as client:
        send(client, "查订单1001")
        send(client, "继续等待订单1001")
        with app.state.database.session() as session:
            anchor = session.get(Conversation, "context-session").layer1_from_msg_id
            assert anchor
        send(client, "再看看订单1001")
        third = model.seen[-1]
        send(client, "继续看订单1001")
        fourth = model.seen[-1]
        with app.state.database.session() as session:
            assert session.get(Conversation, "context-session").layer1_from_msg_id == anchor
    contents = [item.content for item in third]
    assert first_answer not in contents
    assert first_answer[:60] + "…（略）" in contents
    tools = [item for item in third if isinstance(item, ToolMessage)]
    assert any("已调用 query_order，结果从略" in item.content for item in tools)
    small_original = next(item for item in model.seen[1] if isinstance(item, ToolMessage) and item.tool_call_id == "small-action")
    assert any(item.tool_call_id == "small-action" and item.content == small_original.content for item in tools)
    calls = [call for item in third for call in getattr(item, "tool_calls", [])]
    assert {call["id"] for call in calls} == {item.tool_call_id for item in tools}
    assert [item.model_dump() for item in third[1:-2]] == [item.model_dump() for item in fourth[1:len(third)-2]]


def test_startup_logs_acceptance_budget_and_warns_when_no_turn_fits(make_app):
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture()
    logging.getLogger("app").addHandler(handler)
    try:
        app = make_app(FakeChatModel(), model_context_window=18000, max_output_tokens=2000,
                       agent_max_steps=3, tool_result_max_tokens=1200, rerank_top_k=5)
        with TestClient(app):
            pass
        assert any("fixed=5250 peak=7100 sliding=5650 layer1=3954 layer2=1695" in line for line in records)
        app = make_app(FakeChatModel(), model_context_window=1)
        with TestClient(app):
            pass
        assert any("上下文预算不足" in line for line in records)
    finally:
        logging.getLogger("app").removeHandler(handler)


def test_model_context_log_keeps_multiline_summary_on_one_physical_line(make_app):
    summary = "第一段：订单1001等待补发。\n\n第二段：顾客要求确认进度。"
    app = make_app(FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "正在查询。"}],
    ))
    with app.state.database.session() as session:
        session.add(Conversation(
            id="summary-log",
            user_id="guest",
            status="进行中",
            summary=summary,
        ))
        session.commit()

    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture()
    logging.getLogger("app").addHandler(handler)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/chat/stream",
                json={"message": "订单1001到哪了", "session_id": "summary-log"},
            )
            assert parse_sse(response.text)[-1][0] == "done"
    finally:
        logging.getLogger("app").removeHandler(handler)

    model_context = [line for line in records if line.startswith("model_ctx ")]
    assert model_context
    assert json.dumps(summary, ensure_ascii=False) in model_context[-1]
    assert "第一段：订单1001等待补发。" in model_context[-1]
    assert "第二段：顾客要求确认进度。" in model_context[-1]
    assert "\n" not in model_context[-1]
