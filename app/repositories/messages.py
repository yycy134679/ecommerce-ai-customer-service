from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from ..db.database import Database
from ..db.models import Message


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: str
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str | None = None


@dataclass(frozen=True)
class NewMessage:
    role: str
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


def list_messages(database: Database, conversation_id: str) -> list[StoredMessage]:
    with database.session() as session:
        rows = session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id)
        ).all()
        return [
            StoredMessage(
                id=row.id,
                role=row.role,
                content=row.content,
                tool_calls=list(row.tool_calls or []),
                tool_call_id=row.tool_call_id,
            )
            for row in rows
        ]


def append_messages(
    database: Database, conversation_id: str, messages: list[NewMessage]
) -> list[int]:
    """写入可回放的对话消息，返回 user/assistant 的数据库 id。"""

    with database.session() as session:
        rows = [
            Message(
                conversation_id=conversation_id,
                role=item.role,
                content=item.content,
                tool_calls=item.tool_calls,
                tool_call_id=item.tool_call_id,
            )
            for item in messages
            if item.role in {"user", "assistant"}
        ]
        session.add_all(rows)
        session.flush()
        ids = [row.id for row in rows]
        session.commit()
        return ids


def list_dialogue_range(
    database: Database,
    conversation_id: str,
    after_id: int,
    upto_id: int,
) -> list[StoredMessage]:
    """按 id 左开右闭区间读取可进入摘要的对话消息。"""

    if upto_id < after_id:
        raise ValueError("对话消息范围无效")
    with database.session() as session:
        rows = session.scalars(
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.id > after_id,
                Message.id <= upto_id,
                Message.role.in_(("user", "assistant")),
            )
            .order_by(Message.id)
        ).all()
        return [
            StoredMessage(
                id=row.id,
                role=row.role,
                content=row.content,
                tool_calls=list(row.tool_calls or []),
                tool_call_id=row.tool_call_id,
            )
            for row in rows
        ]
