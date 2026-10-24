from fastapi.testclient import TestClient

from tests.fakes import FakeChatModel
from tests.helpers import chat, parse_sse


def test_stream_events_and_joined_reply(make_app):
    model = FakeChatModel(turns=[{"text": "你好，我是售后客服。"}])
    app = make_app(model)
    events = chat(app, "你好")

    names = [name for name, _ in events]
    assert names[0] == "session"
    assert names.count("token") > 1
    assert names[-1] == "done"
    assert "".join(data["content"] for name, data in events if name == "token") == (
        "你好，我是售后客服。"
    )
    assert model.seen[0][0].type == "system"
    assert "测试店铺" in model.seen[0][0].content


def test_legacy_chat_path_does_not_bind_the_agent_control_tool_yet(make_app):
    model = FakeChatModel(turns=[{"text": "好的"}])
    app = make_app(model)

    chat(app, "测试")

    assert model.bind_calls[-1]["names"] == [
        "query_order",
        "query_product",
        "query_logistics",
        "query_faq",
        "create_ticket",
    ]


def test_empty_message_returns_422(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "   "})
    assert response.status_code == 422


def test_upstream_failure_ends_with_error_event(make_app):
    model = FakeChatModel(fail=True)
    app = make_app(model)
    events = chat(app, "这轮会失败")
    assert events[-1][0] == "error"
    assert events[-1][1]["message"] == "模型服务暂时不可用，请稍后重试"
    assert all(name != "done" for name, _ in events)


def test_health(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_sse_response_content_type(make_app):
    app = make_app(FakeChatModel(turns=[{"text": "好的"}]))
    with TestClient(app) as client:
        with client.stream("POST", "/chat/stream", json={"message": "测试"}) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            body = response.read().decode()
    assert parse_sse(body)[-1][0] == "done"
