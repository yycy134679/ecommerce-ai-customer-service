from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.db.models import Conversation, Message
from tests.fakes import FakeChatModel
from tests.helpers import chat, message_rows


def test_history_is_trimmed_to_budget_and_keeps_newest(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "最新回答"}]
    )
    app = make_app(model, context_window_max_tokens=300)
    session_id = "long-session"
    with app.state.database.session() as session:
        session.add(Conversation(id=session_id, user_id="guest", status="进行中"))
        for index in range(12):
            session.add(
                Message(
                    conversation_id=session_id,
                    role="user",
                    content=f"旧问题{index}" + "详细描述" * 30,
                )
            )
            session.add(
                Message(
                    conversation_id=session_id,
                    role="assistant",
                    content=f"旧回答{index}" + "补充说明" * 30,
                )
            )
        session.commit()

    chat(app, "最新问题", session_id=session_id)

    messages = model.seen[-1]
    assert messages[0].type == "system"
    sent_history = messages[1:-2]
    assert sent_history[0].type == "human"
    assert count_tokens_approximately(sent_history, chars_per_token=1.2) <= 300
    joined = "".join(message.content for message in sent_history)
    assert "旧问题11" in joined
    assert "旧问题0" not in joined
    assert messages[-2].content == "最新问题"


def test_full_history_is_not_lost(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "回答"}]
    )
    app = make_app(model, history_max_tokens=120)
    session_id = "keep-all"
    with app.state.database.session() as session:
        session.add(Conversation(id=session_id, user_id="guest", status="进行中"))
        session.add(
            Message(
                conversation_id=session_id,
                role="user",
                content="旧问题" + "很多字" * 80,
            )
        )
        session.add(
            Message(
                conversation_id=session_id,
                role="assistant",
                content="旧回答" + "很多字" * 80,
            )
        )
        session.commit()
    chat(app, "新问题", session_id=session_id)
    stored = message_rows(app, session_id)
    assert len(stored) == 4
    assert stored[0][1].startswith("旧问题")


def test_trimming_keeps_tool_call_pairs(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "最新回答"}]
    )
    app = make_app(model, history_max_tokens=140)
    session_id = "tool-history"
    with app.state.database.session() as session:
        session.add(Conversation(id=session_id, user_id="guest", status="进行中"))
        for index in range(8):
            session.add(
                Message(
                    conversation_id=session_id,
                    role="user",
                    content=f"旧问题{index}" + "详细描述" * 20,
                )
            )
            session.add(
                Message(
                    conversation_id=session_id,
                    role="assistant",
                    content=f"旧回答{index}" + "补充说明" * 20,
                )
            )
        session.add_all(
            [
                Message(
                    conversation_id=session_id,
                    role="user",
                    content="订单 1001 的物流到哪了",
                ),
                Message(
                    conversation_id=session_id,
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": "call_old",
                            "name": "query_logistics",
                            "args": {"tracking_no": "TRKc2hpcG1lbnQ6MTAwMQ"},
                        }
                    ],
                ),
                Message(
                    conversation_id=session_id,
                    role="tool",
                    content='{"ok": true, "data": {"status": "运输中"}}',
                    tool_call_id="call_old",
                ),
                Message(
                    conversation_id=session_id,
                    role="assistant",
                    content="订单 1001 正在运输中。",
                ),
            ]
        )
        session.commit()

    chat(app, "最新问题", session_id=session_id)

    sent = model.seen[0][1:-1]
    call_ids = set()
    tool_ids = set()
    for message in sent:
        if message.type == "ai":
            call_ids.update(call["id"] for call in message.tool_calls)
        if isinstance(message, ToolMessage):
            tool_ids.add(message.tool_call_id)
    assert tool_ids <= call_ids
    assert call_ids == tool_ids
    assert sent[0].type == "human"


def test_checkpoint_history_is_trimmed_for_model_without_mutating_saved_state(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {"text": "第一轮回答" + "补充说明" * 30},
            {"text": "第二轮回答"},
            {"text": "第三轮回答"},
        ],
    )
    app = make_app(model, context_window_max_tokens=70)

    with TestClient(app) as client:
        for message in (
            "第一轮问题" + "详细描述" * 30,
            "第二轮问题",
            "第三轮问题",
        ):
            response = client.post(
                "/chat/stream",
                json={"message": message, "session_id": "checkpoint-trim"},
            )
            assert response.status_code == 200
        snapshot = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "checkpoint-trim"}},
        )

    sent = model.seen[-1]
    history = sent[1:-2]
    assert count_tokens_approximately(history, chars_per_token=1.2) <= 70
    assert sent[-2].content == "第三轮问题"
    assert "第二轮问题" in [message.content for message in history]
    assert all("第一轮问题" not in str(message.content) for message in sent)
    assert [message.content for message in snapshot.values["messages"]][::2] == [
        "第一轮问题" + "详细描述" * 30,
        "第二轮问题",
        "第三轮问题",
    ]
