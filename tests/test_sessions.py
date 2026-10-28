from tests.fakes import FakeChatModel
from tests.helpers import chat, message_rows


def test_second_turn_uses_first_turn_context(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "第一轮回答"}, {"text": "第二轮回答"}],
    )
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
    assert messages[-2].content == "那怎么换货"
    assert "那怎么换货" in messages[-1].content


def test_sessions_are_isolated(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "A 的回答"}, {"text": "B 的回答"}],
    )
    app = make_app(model)
    a = chat(app, "A 的问题")
    b = chat(app, "B 的问题")
    assert a[0][1]["session_id"] != b[0][1]["session_id"]

    b_messages = [message.content for message in model.seen[1]]
    assert "B 的问题" in b_messages
    assert "A 的问题" not in b_messages
    assert "A 的回答" not in b_messages


def test_agent_failure_cleans_checkpoint_and_next_turn_has_no_failed_text(make_app):
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"fail": True}])
    app = make_app(model)
    first = chat(app, "这一轮会失败")
    session_id = first[0][1]["session_id"]
    assert [name for name, _ in first] == ["session", "progress_start", "error"]
    assert message_rows(app, session_id) == []

    model.fail = False
    model.turns = [{"text": "重新开始"}]
    second = chat(app, "重新开始", session_id=session_id)

    rows = message_rows(app, session_id)
    assert second[-1][0] == "done"
    assert [(role, content) for role, content, _, _ in rows] == [
        ("user", "重新开始"),
        ("assistant", "重新开始"),
    ]
    messages = [message.content for message in model.seen[-1]]
    assert "这一轮会失败" not in messages
    assert "这一轮会失败" not in "".join(
        data["content"] for name, data in second if name == "token"
    )


def test_history_is_stored_as_messages(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "收到"}]
    )
    app = make_app(model)
    events = chat(app, "查询订单")
    session_id = events[0][1]["session_id"]
    rows = message_rows(app, session_id)
    assert [(role, content) for role, content, _, _ in rows] == [
        ("user", "查询订单"),
        ("assistant", "收到"),
    ]


def test_history_survives_new_app_instance(make_app, tmp_path):
    database_url = f"sqlite+pysqlite:///{tmp_path}/restart.sqlite"
    first_model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "第一轮回答"}]
    )
    first_app = make_app(first_model, database_url=database_url)
    events = chat(first_app, "我买的卫衣小了")
    session_id = events[0][1]["session_id"]

    second_model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"text": "第二轮回答"}]
    )
    second_app = make_app(second_model, database_url=database_url)
    chat(second_app, "那怎么换货", session_id=session_id)

    contents = [message.content for message in second_model.seen[0]]
    assert "我买的卫衣小了" in contents
    assert "第一轮回答" in contents
    assert second_model.seen[0][-2].content == "那怎么换货"
