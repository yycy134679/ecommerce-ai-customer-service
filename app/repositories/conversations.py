from __future__ import annotations

from sqlalchemy import func, insert, select

from ..db.database import Database
from ..db.models import Conversation, ConversationSummary, Message


def ensure_conversation(database: Database, conversation_id: str) -> str:
    """确保会话壳存在，返回当前状态。"""

    with database.session() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            session.execute(
                insert(Conversation).values(
                    id=conversation_id, user_id="guest", status="进行中"
                )
            )
            session.commit()
            return "进行中"
        return conversation.status


def set_status(database: Database, conversation_id: str, status: str) -> None:
    with database.session() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError("会话不存在")
        conversation.status = status
        session.commit()


def read_context(database: Database, conversation_id: str) -> dict[str, str | int | None]:
    """读取会话的摘要投影和三层上下文锚点。"""

    with database.session() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError("会话不存在")
        return {
            "summary": conversation.summary,
            "summary_upto_msg_id": conversation.summary_upto_msg_id,
            "layer1_from_msg_id": conversation.layer1_from_msg_id,
        }


def update_layer1_anchor(
    database: Database, conversation_id: str, anchor: int
) -> None:
    """将层 1 起点锚点单调向后移动。"""

    with database.session() as session:
        conversation = session.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .with_for_update()
        )
        if conversation is None:
            raise ValueError("会话不存在")
        current = conversation.layer1_from_msg_id or 0
        if anchor > current:
            conversation.layer1_from_msg_id = anchor
            session.commit()


def append_summary(
    database: Database,
    conversation_id: str,
    from_msg_id: int,
    upto_msg_id: int,
    content: str,
    inject_segments: int,
) -> int:
    """追加一段摘要，并在同一事务更新投影与摘要锚点。"""

    if from_msg_id <= 0 or upto_msg_id < from_msg_id:
        raise ValueError("摘要消息范围无效")
    if inject_segments <= 0:
        raise ValueError("注入摘要段数必须大于 0")

    with database.session() as session:
        conversation = session.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .with_for_update()
        )
        if conversation is None:
            raise ValueError("会话不存在")
        covered = conversation.summary_upto_msg_id or 0
        if from_msg_id <= covered:
            raise ValueError("摘要范围与已提交区间重叠")
        seq = int(
            session.scalar(
                select(func.coalesce(func.max(ConversationSummary.seq), 0)).where(
                    ConversationSummary.conversation_id == conversation_id
                )
            )
            or 0
        ) + 1
        session.add(
            ConversationSummary(
                conversation_id=conversation_id,
                seq=seq,
                from_msg_id=from_msg_id,
                upto_msg_id=upto_msg_id,
                content=content,
            )
        )
        session.flush()
        recent = session.scalars(
            select(ConversationSummary)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq.desc())
            .limit(inject_segments)
        ).all()
        conversation.summary = "\n\n".join(
            item.content for item in reversed(recent)
        )
        conversation.summary_upto_msg_id = max(
            conversation.summary_upto_msg_id or 0, upto_msg_id
        )
        session.commit()
        return seq


def list_recent_summaries(
    database: Database, conversation_id: str, limit: int = 3
) -> list[dict[str, str | int | object]]:
    """按段号升序返回最近几段摘要。"""

    with database.session() as session:
        rows = session.scalars(
            select(ConversationSummary)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq.desc())
            .limit(limit)
        ).all()
        return [
            {
                "seq": row.seq,
                "from_msg_id": row.from_msg_id,
                "upto_msg_id": row.upto_msg_id,
                "content": row.content,
                "created_at": row.created_at,
            }
            for row in reversed(rows)
        ]


def list_user_conversations(
    database: Database, user_id: str, limit: int = 50
) -> list[dict[str, object]]:
    """列出用户最近会话，并带首问预览和摘要状态。"""

    with database.session() as session:
        conversations = session.scalars(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.created_at.desc(), Conversation.id.desc())
            .limit(limit)
        ).all()
        conversation_ids = [conversation.id for conversation in conversations]
        previews: dict[str, str] = {}
        if conversation_ids:
            messages = session.execute(
                select(Message.conversation_id, Message.content)
                .where(
                    Message.conversation_id.in_(conversation_ids),
                    Message.role == "user",
                )
                .order_by(Message.id)
            )
            for conversation_id, content in messages:
                if conversation_id not in previews:
                    previews[conversation_id] = " ".join(content.split())[:40]
        return [
            {
                "id": conversation.id,
                "created_at": conversation.created_at,
                "preview": previews.get(conversation.id, ""),
                "has_summary": bool((conversation.summary or "").strip()),
            }
            for conversation in conversations
        ]
