from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import func, select

from ..config import load_settings
from ..tools.business import _logistics_for_id
from .database import Database
from .models import Conversation, Faq, Message, Ticket


FAQ_SEED = [
    ("退货政策是什么？", "签收后 7 天内，商品不影响二次销售即可申请退货。贴身衣物、定制商品和已拆封的食品不支持无理由退货。", "退货"),
    ("怎么申请换货？", "签收后 7 天内在订单页选择换货，填写要更换的规格并寄回商品。仓库验收后 1 个工作日内发出新商品。", "换货"),
    ("退款多久到账？", "仓库收到退货并验收通过后，退款原路退回，通常 1 到 3 个工作日到账，具体以支付渠道为准。", "退款"),
    ("运费怎么计算？", "单笔订单满 99 元包邮，未满 99 元收取 8 元运费。偏远地区运费以结算页显示为准。", "运费"),
    ("退货运费谁承担？", "商品质量问题由商家承担运费；非质量问题的无理由退货，寄回运费由顾客承担。", "运费"),
    ("可以开发票吗？", "支持开具电子普通发票。下单时填写抬头和税号，订单完成后 24 小时内发送到预留邮箱。", "发票"),
    ("发票怎么开？", "在订单详情页点击申请发票，填写抬头、税号和邮箱。已开票的订单不支持修改抬头，请核对后再提交。", "发票"),
    ("快递显示签收但没收到怎么办？", "先联系快递员确认投放位置，并查看门卫或驿站。仍未找到时回复“转人工”，我们会向承运商发起查件。", "签收异常"),
    ("商品有质量问题怎么处理？", "拍摄商品问题和外包装照片，在订单页提交售后申请。核实后可选择换货、退货退款或补发配件。", "售后"),
    ("支持七天无理由退货吗？", "大部分商品支持签收后 7 天内无理由退货，商品需保持完好、吊牌齐全。定制类和贴身类商品除外。", "退货"),
    ("订单可以修改收货地址吗？", "未发货的订单可以联系客服修改地址；已发货的订单需要联系承运商改派，可能产生额外费用。", "订单"),
    ("怎么联系人工客服？", "在对话中回复“转人工”，系统会创建工单并安排人工客服跟进。", "售后"),
]


def seed(database: Database) -> dict[str, int]:
    with database.session() as session:
        existing_questions = set(session.scalars(select(Faq.question)).all())
        for question, answer, category in FAQ_SEED:
            if question not in existing_questions:
                session.add(Faq(question=question, answer=answer, category=category))
        session.commit()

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
            call_id = "call_demo_logistics"
            logistics = json.dumps(
                {"ok": True, "data": _logistics_for_id("1001")},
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
                                "id": call_id,
                                "name": "query_logistics",
                                "args": {"order_id": "1001"},
                            }
                        ],
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="tool",
                        content=logistics,
                        tool_call_id=call_id,
                    ),
                    Message(
                        conversation_id="demo-1001",
                        role="assistant",
                        content="订单 1001 已发货，快件正在运输中，预计明天送达。需要我继续帮你跟进吗？",
                    ),
                ]
            )
            session.commit()

        ticket = session.scalar(
            select(Ticket).where(Ticket.conversation_id == "demo-1001")
        )
        if ticket is None:
            prefix = "TK" + datetime.now(timezone.utc).strftime("%Y%m%d")
            count = session.scalar(
                select(func.count())
                .select_from(Ticket)
                .where(Ticket.ticket_no.like(prefix + "%"))
            )
            session.add(
                Ticket(
                    ticket_no=f"{prefix}{(count or 0) + 1:06d}",
                    conversation_id="demo-1001",
                    description="演示工单：顾客查询订单 1001 的物流后希望人工跟进",
                    ticket_type="咨询",
                    status="待处理",
                )
            )
            session.commit()

        return {
            "faq": session.scalar(select(func.count()).select_from(Faq)) or 0,
            "conversations": session.scalar(
                select(func.count()).select_from(Conversation)
            )
            or 0,
            "messages": session.scalar(select(func.count()).select_from(Message))
            or 0,
            "tickets": session.scalar(select(func.count()).select_from(Ticket)) or 0,
        }


def main() -> None:
    settings = load_settings()
    counts = seed(Database(settings.database_url))
    print(
        "演示数据已就绪："
        f"faq {counts['faq']} 条，"
        f"会话 {counts['conversations']} 个，"
        f"消息 {counts['messages']} 条，"
        f"工单 {counts['tickets']} 张"
    )


if __name__ == "__main__":
    main()
