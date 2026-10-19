from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from ..db.database import Database
from ..db.models import Conversation, Ticket


def create_ticket(
    database: Database,
    conversation_id: str,
    description: str,
    ticket_type: str,
) -> dict[str, str]:
    """创建工单并把会话标为已转人工；工单号撞车时重新取号。"""

    prefix = "TK" + datetime.now(timezone.utc).strftime("%Y%m%d")
    for _ in range(3):
        with database.session() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                raise ValueError("会话不存在")
            count = session.scalar(
                select(func.count())
                .select_from(Ticket)
                .where(Ticket.ticket_no.like(prefix + "%"))
            )
            ticket_no = f"{prefix}{(count or 0) + 1:06d}"
            ticket = Ticket(
                ticket_no=ticket_no,
                conversation_id=conversation_id,
                description=description,
                ticket_type=ticket_type,
                status="待处理",
            )
            conversation.status = "已转人工"
            session.add(ticket)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                continue
            return {
                "ticket_no": ticket_no,
                "ticket_type": ticket_type,
                "status": "待处理",
            }
    raise RuntimeError("工单号分配失败")
