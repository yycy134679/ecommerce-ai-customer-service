from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from app.agent.workflow import GREETING_REPLY
from tests.fakes import FakeChatModel
from tests.helpers import chat, message_rows, parse_sse


class PartialFailureModel(FakeChatModel):
    """先流式返回正文再模拟上游中断，验证已发送正文的保留与终止规则。"""

    async def _astream(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.seen.append(list(messages))
        for piece in ("部分", "正文"):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
        raise RuntimeError("流式中断")


def test_stream_events_and_joined_reply(make_app):
    model = FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95})
    app = make_app(model)
    events = chat(app, "你好")

    names = [name for name, _ in events]
    assert names[0] == "session"
    assert names.count("token") >= 1
    assert names[-1] == "done"
    assert "".join(data["content"] for name, data in events if name == "token") == GREETING_REPLY
    assert model.seen == []


def test_chat_uses_injected_coreference_model_through_runtime(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "好的"}])
    coreference = FakeChatModel()
    app = make_app(model, coreference_model=coreference)

    events = chat(app, "订单情况")

    assert events[-1][0] == "done"
    assert coreference.structured_calls == 1
    assert model.structured_calls == 1
    assert model.seen


def test_agent_binds_registered_business_tools_and_gates_writes(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "好的"}]
    )
    app = make_app(model)

    chat(app, "测试")

    assert set(model.bind_calls[-1]["names"]) == {'query_order', 'query_product', 'query_logistics', 'query_faq', 'suggest_actions', 'query_promotions', 'create_ticket'}


def test_empty_message_returns_422(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "   "})
    assert response.status_code == 422


def test_http_rejects_too_many_input_tokens_without_clearing_pause(make_app):
    from tests.test_refund_flow import refund_model

    model = refund_model()
    app = make_app(model, max_user_input_tokens=2000)
    with TestClient(app) as client:
        paused = client.post(
            "/chat/stream", json={"message": "我要退款", "session_id": "long-input"}
        )
        paused_events = parse_sse(paused.text)
        assert paused_events[-1][0] == "interrupt"
        calls_before = model.structured_calls
        snapshot_before = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "long-input"}},
        )

        response = client.post(
            "/chat/stream",
            json={"message": "长" * 3000, "session_id": "long-input"},
        )

        assert response.status_code == 422
        assert "上限" in response.json()["detail"]
        assert "缩短" in response.json()["detail"]
        snapshot_after = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "long-input"}},
        )
        assert snapshot_after.next == snapshot_before.next == ("fetch_order",)
        assert snapshot_after.values["user_message"] == "我要退款"
        assert model.structured_calls == calls_before

        chosen = paused_events[-1][1]["orders"][0]["order_id"]
        resumed = client.post(
            "/api/actions/resume",
            json={"session_id": "long-input", "order_id": chosen},
        )
        assert parse_sse(resumed.text)[-1][0] == "done"


def test_run_turn_rejects_too_many_input_tokens_before_model_or_audit(make_app):
    from app.services.context import UserInputTooLong

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "不应调用。"}],
    )
    app = make_app(model, max_user_input_tokens=2000)
    with TestClient(app) as client:
        with pytest.raises(UserInputTooLong, match="上限.*缩短"):
            client.portal.call(
                app.state.agent_runtime.run_turn,
                "too-long-direct",
                "长" * 3000,
            )

        async def rejected_stream():
            with pytest.raises(UserInputTooLong, match="上限.*缩短"):
                await anext(
                    app.state.agent_runtime.stream_turn(
                        "too-long-stream", "长" * 3000
                    )
                )

        client.portal.call(rejected_stream)
        assert client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": "too-long-direct"}},
        ).metadata is None
    assert model.seen == []
    assert message_rows(app, "too-long-direct") == []
    assert message_rows(app, "too-long-stream") == []


def test_agent_upstream_failure_ends_with_error_without_audit(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"fail": True}])
    app = make_app(model)
    events = chat(app, "这轮会失败")
    names = [name for name, _ in events]
    assert names == ["session", "progress_start", "error"]
    assert all(name != "done" for name in names)
    assert not [data for name, data in events if name == "token"]
    assert message_rows(app, events[0][1]["session_id"]) == []


def test_stream_error_after_partial_body_keeps_sent_text_and_ends_without_done(make_app):
    model = PartialFailureModel(
        structured_args={"intent": "订单", "confidence": 0.95}
    )
    app = make_app(model)

    events = chat(app, "这轮中途失败")

    names = [name for name, _ in events]
    assert names[-1] == "error"
    assert names.count("error") == 1
    assert "done" not in names
    assert "actions" not in names
    # 错误发生前已经发送的正文保留，错误之后没有新的 token。
    assert "".join(
        data["content"] for name, data in events if name == "token"
    ) == "部分正文"
    assert names.index("error") == len(names) - 1
    assert message_rows(app, events[0][1]["session_id"]) == []


def test_health(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_sse_response_content_type(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "好的"}]))
    with TestClient(app) as client:
        with client.stream("POST", "/chat/stream", json={"message": "测试"}) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            body = response.read().decode()
    assert parse_sse(body)[-1][0] == "done"
