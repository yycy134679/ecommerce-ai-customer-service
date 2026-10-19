from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from ..db.database import Database
from ..db.models import Message


@dataclass(frozen=True)
class StoredMessage:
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
                role=row.role,
                content=row.content,
                tool_calls=list(row.tool_calls or []),
                tool_call_id=row.tool_call_id,
            )
            for row in rows
        ]


def append_messages(
    database: Database, conversation_id: str, messages: list[NewMessage]
) -> None:
    """一轮对话的全部消息在一个事务里写入。"""

    with database.session() as session:
        session.add_all(
            [
                Message(
                    conversation_id=conversation_id,
                    role=item.role,
                    content=item.content,
                    tool_calls=item.tool_calls,
                    tool_call_id=item.tool_call_id,
                )
                for item in messages
            ]
        )
        session.commit()
