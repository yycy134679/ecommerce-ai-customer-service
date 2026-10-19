from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from ..db.database import Database
from ..db.models import Conversation, Ticket


def next_ticket_no(session, prefix: str) -> str:
    """按当日最大序号加一取号，避免删除中间号后反复撞号。"""

    latest = session.scalar(
        select(func.max(Ticket.ticket_no)).where(
            Ticket.ticket_no.like(prefix + "%")
        )
    )
    sequence = int(latest[len(prefix) :]) + 1 if latest else 1
    return f"{prefix}{sequence:06d}"


def create_ticket(
    database: Database,
    conversation_id: str,
    description: str,
    ticket_type: str,
) -> dict[str, str]:
    """创建工单并把会话标为已转人工；工单号撞车时重新取号。"""

    prefix = "TK" + datetime.now(timezone.utc).strftime("%Y%m%d")
    candidate: int | None = None
    for _ in range(3):
        with database.session() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                raise ValueError("会话不存在")
            if candidate is None:
                ticket_no = next_ticket_no(session, prefix)
            else:
                ticket_no = f"{prefix}{candidate:06d}"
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
                candidate = int(ticket_no[len(prefix) :]) + 1
                continue
            return {
                "ticket_no": ticket_no,
                "ticket_type": ticket_type,
                "status": "待处理",
            }
    raise RuntimeError("工单号分配失败")
