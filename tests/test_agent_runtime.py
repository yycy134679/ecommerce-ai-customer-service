import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
from tests.fakes import FakeChatModel
from tests.helpers import add_history, conversation_status


def run_turn(client: TestClient, app, conversation_id: str, message: str) -> dict:
    runtime = app.state.agent_runtime
    return client.portal.call(runtime.run_turn, conversation_id, message)


def test_two_turns_share_messages_and_reset_round_fields(make_app):
    model = FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95})
    app = make_app(model)

    with TestClient(app) as client:
        graph = app.state.agent_runtime.graph
        run_turn(client, app, "shared-session", "第一轮")
        config = {"configurable": {"thread_id": "shared-session"}}
        client.portal.call(
            app.state.agent_runtime.graph.aupdate_state,
            config,
            {
                "intent": "投诉",
                "route": "投诉",
                "retrieval_candidates": [{"id": 1}],
                "retrieval_diagnostics": {"best_score": 0.2},
                "evidence": [{"chunk_id": 1}],
                "evidence_context": "旧证据",
                "evidence_strength": "strong",
                "final_answer": "旧回答",
                "turn_status": "succeeded",
                "agent_steps": 4,
                "token_usage": {
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "total_tokens": 14,
                },
                "action_suggestions": [{"type": "transfer_human"}],
                "stop_reason": "old_stop",
                "trace": {"node": "old"},
            },
        )

        state = run_turn(client, app, "shared-session", "第二轮")
        assert app.state.agent_runtime.graph is graph

    contents = [message.content for message in state["messages"]]
    assert contents[0] == "第一轮"
    assert "售后客服" in contents[1]
    assert contents[2] == "第二轮"
    assert "售后客服" in contents[3]
    assert state["intent"] == "闲聊"
    assert state["route"] == "固定话术"
    assert state["retrieval_candidates"] == []
    assert state["retrieval_diagnostics"] == {}
    assert state["evidence"] == []
    assert state["evidence_context"] == ""
    assert state["evidence_strength"] is None
    assert "售后客服" in state["final_answer"]
    assert state["turn_status"] == "succeeded"
    assert state["agent_steps"] == 0
    assert state["token_usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    assert state["action_suggestions"] == []
    assert state["stop_reason"] == "small_talk_fixed_reply"
    assert state["trace"]["intent"] == "闲聊"
    assert state["trace"]["audit"]["written"] is True
    assert state["conversation_id"] == "shared-session"
    assert state["customer_id"] == "guest"
    assert state["user_message"] == "第二轮"


def test_different_conversations_do_not_share_messages(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}))

    with TestClient(app) as client:
        first = run_turn(client, app, "session-a", "A 的问题")
        second = run_turn(client, app, "session-b", "B 的问题")

    assert [message.content for message in first["messages"]][0] == "A 的问题"
    assert [message.content for message in second["messages"]][0] == "B 的问题"
    assert "B 的问题" not in [message.content for message in first["messages"]]
    assert "A 的问题" not in [message.content for message in second["messages"]]


def test_checkpoint_file_continues_after_app_rebuild(make_app, tmp_path):
    database_url = f"sqlite+pysqlite:///{tmp_path}/restart.sqlite"
    checkpoint_path = f"{tmp_path}/restart-checkpoints.sqlite"
    first_app = make_app(
        FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}),
        database_url=database_url,
        checkpoint_path=checkpoint_path,
    )
    with TestClient(first_app) as client:
        run_turn(client, first_app, "restart-session", "重启前")

    second_app = make_app(
        FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}),
        database_url=database_url,
        checkpoint_path=checkpoint_path,
    )
    with TestClient(second_app) as client:
        state = run_turn(client, second_app, "restart-session", "重启后")

    contents = [message.content for message in state["messages"]]
    assert contents[0] == "重启前"
    assert "售后客服" in contents[1]
    assert contents[2] == "重启后"
    assert "售后客服" in contents[3]


def test_legacy_conversation_without_checkpoint_loads_mysql_history(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}))
    add_history(
        app,
        "legacy-session",
        [("user", "旧问题"), ("assistant", "旧回答")],
    )

    with TestClient(app) as client:
        state = run_turn(client, app, "legacy-session", "新问题")

    contents = [message.content for message in state["messages"]]
    assert contents[:3] == ["旧问题", "旧回答", "新问题"]
    assert "售后客服" in contents[3]


def test_checkpoint_becomes_context_source_after_first_turn(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}))

    with TestClient(app) as client:
        run_turn(client, app, "checkpoint-source", "检查点里的第一轮")
        add_history(
            app,
            "checkpoint-source",
            [("user", "只存在 MySQL 的旧消息")],
        )
        state = run_turn(client, app, "checkpoint-source", "第二轮")

    contents = [message.content for message in state["messages"]]
    assert contents[0] == "检查点里的第一轮"
    assert "售后客服" in contents[1]
    assert contents[2] == "第二轮"
    assert "只存在 MySQL 的旧消息" not in contents


def test_new_conversation_gets_a_mysql_shell(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}))

    with TestClient(app) as client:
        run_turn(client, app, "new-session", "你好")

    assert conversation_status(app, "new-session") == "进行中"


def test_app_lifespan_can_start_and_close_repeatedly(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}))

    with TestClient(app) as client:
        run_turn(client, app, "repeat-session", "第一次启动")
    with TestClient(app) as client:
        state = run_turn(client, app, "repeat-session", "第二次启动")

    contents = [message.content for message in state["messages"]]
    assert contents[0] == "第一次启动"
    assert contents[2] == "第二次启动"


def test_apps_inject_fake_model_and_use_separate_checkpoint_files(make_app):
    first_model = FakeChatModel()
    second_model = FakeChatModel()
    first_app = make_app(first_model)
    second_app = make_app(second_model)

    assert first_app.state.chat_model is first_model
    assert second_app.state.chat_model is second_model
    assert (
        first_app.state.settings.checkpoint_path
        != second_app.state.settings.checkpoint_path
    )

    with TestClient(first_app):
        pass
    with TestClient(second_app):
        pass

    assert Path(first_app.state.settings.checkpoint_path).is_file()
    assert Path(second_app.state.settings.checkpoint_path).is_file()


def test_checkpoint_thread_id_is_conversation_id(make_app):
    app = make_app(FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95}))
    conversation_id = "conversation-123"

    with TestClient(app) as client:
        run_turn(client, app, conversation_id, "检查 thread_id")

    with sqlite3.connect(app.state.settings.checkpoint_path) as connection:
        thread_ids = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            )
        ]
    assert thread_ids == [conversation_id]
