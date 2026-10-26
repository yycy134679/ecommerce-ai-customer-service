from datetime import datetime, timedelta
from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

from app.db.database import Database
from app.db.models import Conversation, Message
from app.repositories.conversations import (
    append_summary,
    ensure_conversation,
    list_recent_summaries,
    read_context,
    update_layer1_anchor,
)
from app.repositories.messages import (
    NewMessage,
    append_messages,
    list_dialogue_range,
    list_messages,
)
from tests.fakes import FakeChatModel


def test_append_messages_returns_user_and_assistant_ids_and_skips_tools(make_app):
    app = make_app(FakeChatModel())
    conversation_id = "storage-message-ids"
    ensure_conversation(app.state.database, conversation_id)

    inserted_ids = append_messages(
        app.state.database,
        conversation_id,
        [
            NewMessage("user", "订单 1001 到哪了"),
            NewMessage(
                "assistant",
                "",
                tool_calls=[{"id": "call-1", "name": "query_logistics", "args": {"order_id": "1001"}}],
            ),
            NewMessage("tool", "物流在途中", tool_call_id="call-1"),
            NewMessage("assistant", "包裹正在运输。"),
        ],
    )

    stored = list_messages(app.state.database, conversation_id)
    assert len(inserted_ids) == 3
    assert [message.id for message in stored] == inserted_ids
    assert [message.role for message in stored] == ["user", "assistant", "assistant"]
    assert stored[1].tool_calls == [
        {"id": "call-1", "name": "query_logistics", "args": {"order_id": "1001"}}
    ]


def test_layer1_anchor_only_moves_forward(make_app):
    app = make_app(FakeChatModel())
    conversation_id = "storage-anchors"
    ensure_conversation(app.state.database, conversation_id)

    assert read_context(app.state.database, conversation_id) == {
        "summary": None,
        "summary_upto_msg_id": None,
        "layer1_from_msg_id": None,
    }

    update_layer1_anchor(app.state.database, conversation_id, 20)
    update_layer1_anchor(app.state.database, conversation_id, 10)

    context = read_context(app.state.database, conversation_id)
    assert context["layer1_from_msg_id"] == 20


def test_append_summary_is_append_only_and_updates_projection_and_anchor(make_app):
    app = make_app(FakeChatModel())
    database = app.state.database
    conversation_id = "storage-summaries"
    ensure_conversation(database, conversation_id)
    message_ids = append_messages(
        database,
        conversation_id,
        [
            NewMessage("user", "第一问"),
            NewMessage("assistant", "第一答"),
            NewMessage("user", "第二问"),
        ],
    )
    update_layer1_anchor(database, conversation_id, message_ids[-1])

    first_seq = append_summary(
        database,
        conversation_id,
        from_msg_id=message_ids[0],
        upto_msg_id=message_ids[0],
        content="第一段",
        inject_segments=2,
    )
    second_seq = append_summary(
        database,
        conversation_id,
        from_msg_id=message_ids[0] + 1,
        upto_msg_id=message_ids[1],
        content="第二段",
        inject_segments=2,
    )
    third_seq = append_summary(
        database,
        conversation_id,
        message_ids[1] + 1,
        message_ids[2],
        "第三段",
        2,
    )

    context = read_context(database, conversation_id)
    assert [first_seq, second_seq, third_seq] == [1, 2, 3]
    assert context["summary"] == "第二段\n\n第三段"
    assert context["summary_upto_msg_id"] == message_ids[-1]
    assert context["layer1_from_msg_id"] == message_ids[-1]
    assert [item["seq"] for item in list_recent_summaries(database, conversation_id, 2)] == [2, 3]


def test_append_summary_rejects_an_already_covered_range(make_app):
    app = make_app(FakeChatModel())
    database = app.state.database
    conversation_id = "storage-summary-overlap"
    ensure_conversation(database, conversation_id)
    message_ids = append_messages(
        database,
        conversation_id,
        [
            NewMessage("user", "第一问"),
            NewMessage("assistant", "第一答"),
            NewMessage("user", "第二问"),
        ],
    )
    append_summary(
        database, conversation_id, message_ids[0], message_ids[1], "第一段", 2
    )

    with pytest.raises(ValueError, match="重叠"):
        append_summary(
            database, conversation_id, message_ids[0], message_ids[2], "重复段", 2
        )

    assert len(list_recent_summaries(database, conversation_id, 2)) == 1
    assert read_context(database, conversation_id)["summary_upto_msg_id"] == message_ids[1]


def test_list_dialogue_range_returns_dialogue_in_id_order(make_app):
    app = make_app(FakeChatModel())
    database = app.state.database
    conversation_id = "storage-dialogue-range"
    ensure_conversation(database, conversation_id)
    message_ids = append_messages(
        database,
        conversation_id,
        [
            NewMessage("user", "问题一"),
            NewMessage("assistant", "回答一"),
            NewMessage("user", "问题二"),
            NewMessage(
                "assistant",
                "",
                tool_calls=[{"id": "call-2", "name": "query_order", "args": {"order_id": "1001"}}],
            ),
            NewMessage("assistant", "回答二"),
        ],
    )

    messages = list_dialogue_range(
        database, conversation_id, message_ids[0], message_ids[3]
    )

    assert [message.content for message in messages] == ["回答一", "问题二", ""]
    assert messages[-1].tool_calls == [
        {"id": "call-2", "name": "query_order", "args": {"order_id": "1001"}}
    ]


def test_conversation_list_returns_latest_fifty_with_preview_and_summary_flag(make_app):
    app = make_app(FakeChatModel())
    database = app.state.database
    base = datetime(2026, 1, 1)
    with database.session() as session:
        session.add_all(
            [
                Conversation(
                    id=f"alice-{index:02d}",
                    user_id="alice",
                    status="进行中",
                    created_at=base + timedelta(minutes=index),
                )
                for index in range(52)
            ]
            + [Conversation(id="guest-session", user_id="guest", status="进行中")]
        )
        session.commit()
    append_messages(
        database,
        "alice-51",
        [
            NewMessage("user", "我买的外套尺寸不合适，想退货，请帮我看看订单 1001" + "补" * 20),
            NewMessage("assistant", "可以办理。"),
        ],
    )
    with database.session() as session:
        session.get(Conversation, "alice-51").summary = "顾客想退订单 1001。"
        session.commit()

    with TestClient(app) as client:
        response = client.get("/api/conversations", params={"user_id": "alice"})

    assert response.status_code == 200
    conversations = response.json()
    assert len(conversations) == 50
    assert [item["id"] for item in conversations[:2]] == ["alice-51", "alice-50"]
    assert conversations[0]["preview"] == "我买的外套尺寸不合适，想退货，请帮我看看订单 1001补补补补补补补补补补补补补"
    assert conversations[0]["has_summary"] is True
    assert all(item["id"] != "guest-session" for item in conversations)


def test_conversation_messages_return_plain_dialogue_and_missing_conversation_404(make_app):
    app = make_app(FakeChatModel())
    database = app.state.database
    conversation_id = "history-dialogue"
    ensure_conversation(database, conversation_id)
    append_messages(
        database,
        conversation_id,
        [
            NewMessage("user", "订单 1001 到哪了"),
            NewMessage(
                "assistant",
                "",
                tool_calls=[{"id": "call-1", "name": "query_logistics", "args": {}}],
            ),
            NewMessage("assistant", "   "),
            NewMessage("assistant", "包裹正在运输。"),
        ],
    )
    with database.session() as session:
        session.add(
            Message(
                conversation_id=conversation_id,
                role="tool",
                content="工具原始结果",
                tool_call_id="call-1",
            )
        )
        session.commit()

    with TestClient(app) as client:
        response = client.get(f"/api/conversations/{conversation_id}/messages")
        missing = client.get("/api/conversations/not-found/messages")

    assert response.status_code == 200
    assert response.json() == [
        {"role": "user", "content": "订单 1001 到哪了"},
        {"role": "assistant", "content": "包裹正在运输。"},
    ]
    assert missing.status_code == 404


def test_context_columns_and_summary_table_migration_preserves_old_dialogue(tmp_path, monkeypatch):
    url = f"sqlite+pysqlite:///{tmp_path}/context-migration.sqlite"
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    command.upgrade(config, "0003")
    command.stamp(config, "0006")
    database = Database(url)
    with database.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO conversations (id, user_id, status, created_at) "
                "VALUES ('legacy-context', 'guest', '进行中', CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES ('legacy-context', 'user', '旧原文', CURRENT_TIMESTAMP)"
            )
        )

    command.upgrade(config, "head")

    inspector = inspect(database.engine)
    conversation_columns = {column["name"] for column in inspector.get_columns("conversations")}
    assert {"summary", "summary_upto_msg_id", "layer1_from_msg_id"} <= conversation_columns
    summary_columns = {column["name"] for column in inspector.get_columns("conversation_summaries")}
    assert summary_columns == {
        "id",
        "conversation_id",
        "seq",
        "from_msg_id",
        "upto_msg_id",
        "content",
        "created_at",
    }
    assert any(
        constraint["column_names"] == ["conversation_id", "seq"]
        for constraint in inspector.get_unique_constraints("conversation_summaries")
    )
    assert any(
        index["column_names"] == ["conversation_id", "upto_msg_id"]
        for index in inspector.get_indexes("conversation_summaries")
    )
    with database.engine.connect() as connection:
        assert connection.execute(
            text("SELECT content FROM messages WHERE conversation_id='legacy-context'")
        ).scalar_one() == "旧原文"

    command.downgrade(config, "0006")

    inspector = inspect(database.engine)
    assert "conversation_summaries" not in inspector.get_table_names()
    conversation_columns = {column["name"] for column in inspector.get_columns("conversations")}
    assert not {"summary", "summary_upto_msg_id", "layer1_from_msg_id"} & conversation_columns


@pytest.mark.parametrize("completed_columns", [1, 3])
def test_context_migration_resumes_after_partial_ddl(tmp_path, monkeypatch, completed_columns):
    url = f"sqlite+pysqlite:///{tmp_path}/partial-context.sqlite"
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    command.upgrade(config, "0003")
    command.stamp(config, "0006")
    database = Database(url)
    statements = [
        "ALTER TABLE conversations ADD COLUMN summary TEXT",
        "ALTER TABLE conversations ADD COLUMN summary_upto_msg_id INTEGER",
        "ALTER TABLE conversations ADD COLUMN layer1_from_msg_id INTEGER",
    ]
    with database.engine.begin() as connection:
        for statement in statements[:completed_columns]:
            connection.execute(text(statement))
        connection.execute(text("INSERT INTO conversations (id,user_id,status,created_at) VALUES ('old','guest','进行中',CURRENT_TIMESTAMP)"))
        connection.execute(text("INSERT INTO messages (conversation_id,role,content,created_at) VALUES ('old','user','需要保留的原文',CURRENT_TIMESTAMP)"))

    command.upgrade(config, "0007")

    with database.engine.connect() as connection:
        assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0007"
        assert connection.execute(text("SELECT content FROM messages WHERE conversation_id='old'")).scalar_one() == "需要保留的原文"
    assert "conversation_summaries" in inspect(database.engine).get_table_names()


def test_context_migration_mysql_sql_matches_project_collation(monkeypatch):
    from io import StringIO

    monkeypatch.setenv("DATABASE_URL", "mysql+pymysql://offline:offline@127.0.0.1/offline")
    output = StringIO()
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"), output_buffer=output)
    command.upgrade(config, "0006:0007", sql=True)
    sql = output.getvalue()
    assert "conversation_id VARCHAR(128) COLLATE utf8mb4_unicode_ci" in sql
    assert "COLLATE utf8mb4_unicode_ci;" in sql
