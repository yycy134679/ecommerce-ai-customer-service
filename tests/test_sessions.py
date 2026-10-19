from langchain_core.messages import AIMessage, HumanMessage

from tests.fakes import FakeChatModel
from tests.helpers import chat


def test_second_turn_uses_first_turn_context(make_app):
    model = FakeChatModel(replies=["第一轮回答", "第二轮回答"])
    app = make_app(model)
    first = chat(app, "我买的卫衣小了")
    session_id = first[0][1]["session_id"]
    second = chat(app, "那怎么换货", session_id=session_id)

    assert second[0][1]["session_id"] == session_id
    assert "".join(d["content"] for n, d in second if n == "token") == "第二轮回答"

    messages = model.seen[1]
    contents = [message.content for message in messages]
    assert "我买的卫衣小了" in contents
    assert "第一轮回答" in contents
    assert messages[-1].content == "那怎么换货"


def test_sessions_are_isolated(make_app):
    model = FakeChatModel(replies=["A 的回答", "B 的回答"])
    app = make_app(model)
    a = chat(app, "A 的问题")
    b = chat(app, "B 的问题")
    assert a[0][1]["session_id"] != b[0][1]["session_id"]

    b_messages = [message.content for message in model.seen[1]]
    assert "B 的问题" in b_messages
    assert "A 的问题" not in b_messages
    assert "A 的回答" not in b_messages


def test_failed_turn_is_not_saved(make_app):
    model = FakeChatModel(fail=True)
    app = make_app(model)
    first = chat(app, "这一轮会失败")
    session_id = first[0][1]["session_id"]
    model.fail = False
    chat(app, "重新开始", session_id=session_id)

    messages = [message.content for message in model.seen[1]]
    assert "这一轮会失败" not in messages


def test_history_is_stored_as_messages(make_app):
    model = FakeChatModel(replies=["收到"])
    app = make_app(model)
    events = chat(app, "查询订单")
    session_id = events[0][1]["session_id"]
    history = app.state.sessions.history(session_id)
    assert [type(message) for message in history] == [HumanMessage, AIMessage]
    assert history[0].content == "查询订单"
    assert history[1].content == "收到"
