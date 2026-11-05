from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import func, select

from ..config import load_database_url
from ..repositories.tickets import next_ticket_no
from ..tools.business import _logistics_for_tracking_no, _order_for_id
from .database import Database
from .models import Conversation, Message, Ticket


def seed(database: Database) -> dict[str, int]:
    with database.session() as session:
        conversation = session.get(Conversation, "demo-1001")
        if conversation is None:
            conversation = Conversation(
                id="demo-1001", user_id="guest", status="已转人工"
            )
            session.add(conversation)
            session.commit()

        message_count = session.scalar(
            select(func.count())
            .select_from(Message)
            .where(Message.conversation_id == "demo-1001")
        )
        if not message_count:
            order = _order_for_id("1001")
            tracking_no = str(order["tracking_no"])
            order_call_id = "call_demo_order"
            logistics_call_id = "call_demo_logistics"
            logistics = json.dumps(
                {"ok": True, "data": _logistics_for_tracking_no(tracking_no)},
                ensure_ascii=False,
            )
            session.add_all(
                [
                    Message(
                        conversation_id="demo-1001",
                        role="user",
                        content="订单 1001 的物流到哪了？",
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="assistant",
                        content="",
                        tool_calls=[
                            {
                                "id": order_call_id,
                                "name": "query_order",
                                "args": {"order_id": "1001"},
                            }
                        ],
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="tool",
                        content=json.dumps(
                            {"ok": True, "data": order}, ensure_ascii=False
                        ),
                        tool_call_id=order_call_id,
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="assistant",
                        content="",
                        tool_calls=[
                            {
                                "id": logistics_call_id,
                                "name": "query_logistics",
                                "args": {"tracking_no": tracking_no},
                            }
                        ],
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="tool",
                        content=logistics,
                        tool_call_id=logistics_call_id,
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="assistant",
                        content=(
                            f"订单 1001 的状态为{order['status']}，物流单号 {tracking_no}。"
                            "具体物流信息请以查询结果为准。"
                        ),
                    ),
                ]
            )
            session.commit()

        ticket = session.scalar(
            select(Ticket).where(Ticket.conversation_id == "demo-1001")
        )
        if ticket is None:
            prefix = "TK" + datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
            session.add(
                Ticket(
                    ticket_no=next_ticket_no(session, prefix),
                    conversation_id="demo-1001",
                    description="演示工单：顾客查询订单 1001 的物流后希望人工跟进",
                    ticket_type="咨询",
                    status="待处理",
                )
            )
            session.commit()

        return {
            "conversations": session.scalar(
                select(func.count()).select_from(Conversation)
            )
            or 0,
            "messages": session.scalar(select(func.count()).select_from(Message))
            or 0,
            "tickets": session.scalar(select(func.count()).select_from(Ticket)) or 0,
        }


def main() -> None:
    counts = seed(Database(load_database_url()))
    print(
        "演示数据已就绪："
        f"会话 {counts['conversations']} 个，"
        f"消息 {counts['messages']} 条，"
        f"工单 {counts['tickets']} 张"
    )


if __name__ == "__main__":
    main()
