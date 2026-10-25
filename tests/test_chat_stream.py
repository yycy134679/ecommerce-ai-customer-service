from fastapi.testclient import TestClient

from tests.fakes import FakeChatModel
from tests.helpers import chat, message_rows, parse_sse


def test_stream_events_and_joined_reply(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "你好，我是售后客服。"}])
    app = make_app(model)
    events = chat(app, "你好")

    names = [name for name, _ in events]
    assert names[0] == "session"
    assert names.count("token") >= 1
    assert names[-1] == "done"
    assert "".join(data["content"] for name, data in events if name == "token") == (
        "你好，我是售后客服。"
    )
    assert model.seen[0][0].type == "system"
    assert "MewHelp" in model.seen[0][0].content


def test_agent_binds_only_route_tools_and_never_create_ticket(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "好的"}]
    )
    app = make_app(model)

    chat(app, "测试")

    assert model.bind_calls[-1]["names"] == [
        "query_order",
        "query_product",
        "query_logistics",
        "query_faq",
        "suggest_actions",
    ]


def test_empty_message_returns_422(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "   "})
    assert response.status_code == 422


def test_agent_upstream_failure_ends_with_error_without_audit(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"fail": True}])
    app = make_app(model)
    events = chat(app, "这轮会失败")
    names = [name for name, _ in events]
    assert names == ["session", "error"]
    assert all(name != "done" for name in names)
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
