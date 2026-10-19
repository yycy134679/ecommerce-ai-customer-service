from __future__ import annotations

from ..db.database import Database
from ..db.models import Conversation


def ensure_conversation(database: Database, conversation_id: str) -> str:
    """确保会话壳存在，返回当前状态。"""

    with database.session() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            conversation = Conversation(
                id=conversation_id, user_id="guest", status="进行中"
            )
            session.add(conversation)
            session.commit()
        return conversation.status


def set_status(database: Database, conversation_id: str, status: str) -> None:
    with database.session() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError("会话不存在")
        conversation.status = status
        session.commit()
