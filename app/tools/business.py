from __future__ import annotations

import base64
import binascii
import hashlib
import random
from datetime import datetime, timedelta
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, ConfigDict, Field

from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..repositories.tickets import create_ticket
from ..schemas import RequestType


PRODUCTS = [
    ("云朵卫衣", "奶油白 / M", 199.0),
    ("轻羽冲锋衣", "雾灰 / L", 459.0),
    ("棉感针织衫", "燕麦色 / S", 239.0),
    ("直筒牛仔裤", "深蓝 / 30", 299.0),
    ("羊毛围巾", "驼色 / 均码", 129.0),
    ("帆布托特包", "米白 / 均码", 89.0),
]

STATUS_BY_DIGIT = [
    "待付款",
    "已发货",
    "已签收",
    "待发货",
    "已取消",
    "已发货",
    "已签收",
    "已签收",
    "待发货",
    "已取消",
]

CITIES = ["杭州", "上海", "南京", "苏州", "宁波", "合肥", "武汉", "成都"]
CARRIERS = ["顺丰速运", "中通快递", "圆通速递", "京东物流"]
TRACKING_PREFIX = "TRK"
TRACKING_PAYLOAD_PREFIX = "shipment:"


class OrderIdArgs(BaseModel):
    order_id: str = Field(
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9]+$",
        description="顾客提供的订单号，例如 1001",
    )


class ProductIdArgs(BaseModel):
    product_id: str = Field(
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9]+$",
        description="商品编号，例如 P1001",
    )


class TrackingNoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tracking_no: str = Field(
        min_length=8,
        max_length=58,
        pattern=rf"^{TRACKING_PREFIX}[A-Za-z0-9_-]{{6,55}}$",
        description="物流单号，必须使用 query_order 返回的 tracking_no；订单号不能代替物流单号",
    )


class FaqArgs(BaseModel):
    keyword: str = Field(
        min_length=1,
        max_length=8000,
        description="顾客本轮完整原话，保留型号、数字和条件；查询理解在检索模块内部完成",
    )
    category: str | None = Field(default=None, max_length=255, description="明确已知的知识品类，精确匹配；不确定留空")


class TicketArgs(BaseModel):
    description: str = Field(
        min_length=1,
        pattern=r"\S",
        max_length=500,
        description="用一段话概括顾客的问题和诉求",
    )
    ticket_type: RequestType = Field(description="工单类型，从给定枚举中选择最贴近的一项")


def _stable_random(key: str) -> random.Random:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _product_for_id(product_id: str) -> dict[str, object]:
    digits = "".join(char for char in product_id if char.isdigit())
    if digits:
        index = (int(digits) - 1000) % len(PRODUCTS)
    else:
        index = _stable_random(product_id).randrange(len(PRODUCTS))
    name, spec, price = PRODUCTS[index]
    return {
        "product_id": product_id if product_id.startswith("P") else f"P{1000 + index}",
        "name": name,
        "spec": spec,
        "price": price,
        "stock": 8 + (int(digits or "0") % 40),
        "returnable_within_7_days": index not in {4, 5},
    }


def _base_order_for_id(order_id: str) -> dict[str, object]:
    """演示用订单数据：按订单号生成，不包含物流单号。"""

    rng = _stable_random(order_id)
    last = order_id[-1]
    status = (
        STATUS_BY_DIGIT[int(last)]
        if last.isdigit()
        else rng.choice(["待付款", "待发货", "已发货", "已签收", "已取消"])
    )
    product_index = rng.randrange(len(PRODUCTS))
    product_id = f"P{1000 + product_index}"
    product = _product_for_id(product_id)
    quantity = rng.choice([1, 1, 2])
    created_at = datetime(2026, 10, 18, 9, 30) - timedelta(
        days=rng.randint(1, 8), hours=rng.randint(0, 12)
    )
    return {
        "order_id": order_id,
        "status": status,
        "created_at": created_at.strftime("%Y-%m-%d %H:%M"),
        "amount": round(float(product["price"]) * quantity, 2),
        "currency": "CNY",
        "product_id": product_id,
        "product_name": product["name"],
        "spec": product["spec"],
        "quantity": quantity,
        "shipping_city": rng.choice(CITIES),
    }


def _tracking_no_for_order(order: dict[str, object]) -> str | None:
    if order["status"] not in {"已发货", "已签收"}:
        return None
    # 单号做可逆编码而不是直接拼接订单号，避免 Agent 凭订单号猜出单号而绕过 query_order。
    payload = f"{TRACKING_PAYLOAD_PREFIX}{order['order_id']}".encode("utf-8")
    token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    return f"{TRACKING_PREFIX}{token}"


def _order_for_id(order_id: str) -> dict[str, object]:
    """返回订单及其物流单号；只有已发货和已签收订单有物流单号。"""

    order = _base_order_for_id(order_id)
    shipment = _shipment_for_order(order)
    order["tracking_no"] = shipment["tracking_no"] if shipment else None
    return order


def _shipment_for_order(order: dict[str, object]) -> dict[str, object] | None:
    """按订单生成可复现的发货记录；订单查询和物流详情共用这一份数据。"""

    order_id = str(order["order_id"])
    tracking_no = _tracking_no_for_order(order)
    if tracking_no is None:
        return None

    rng = _stable_random("logistics:" + order_id)
    carrier = rng.choice(CARRIERS)
    city = order["shipping_city"]
    base = datetime(2026, 10, 17, 18, 0) + timedelta(hours=rng.randint(0, 12))
    traces = [
        {
            "time": (base - timedelta(hours=30)).strftime("%m-%d %H:%M"),
            "location": "杭州转运中心",
            "description": "快件已发出",
        },
        {
            "time": (base - timedelta(hours=14)).strftime("%m-%d %H:%M"),
            "location": f"{city}分拨中心",
            "description": "到达分拨中心",
        },
        {
            "time": base.strftime("%m-%d %H:%M"),
            "location": f"{city}市",
            "description": "运输中，正在派送",
        },
    ]
    if order["status"] == "已签收":
        traces.append(
            {
                "time": (base + timedelta(hours=3)).strftime("%m-%d %H:%M"),
                "location": f"{city}市",
                "description": "已签收，签收人：本人",
            }
        )
    latest_location = traces[-1]["location"]
    return {
        "order_id": order_id,
        "carrier": carrier,
        "tracking_no": tracking_no,
        "status": "已签收" if order["status"] == "已签收" else "运输中",
        "current_location": latest_location,
        "estimated_delivery": (
            "已签收"
            if order["status"] == "已签收"
            else (base + timedelta(days=1)).strftime("%Y-%m-%d")
        ),
        "traces": list(reversed(traces)),
    }


def _shipment_for_order_id(order_id: str) -> dict[str, object] | None:
    return _shipment_for_order(_base_order_for_id(order_id))


def _logistics_for_tracking_no(tracking_no: str) -> dict[str, object]:
    try:
        token = tracking_no.removeprefix(TRACKING_PREFIX)
        padded = token + "=" * (-len(token) % 4)
        payload = base64.urlsafe_b64decode(padded).decode("utf-8")
        if not payload.startswith(TRACKING_PAYLOAD_PREFIX):
            raise ValueError("物流单号前缀不匹配")
        order_id = payload.removeprefix(TRACKING_PAYLOAD_PREFIX)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        shipment = None
    else:
        shipment = _shipment_for_order_id(order_id)
    if shipment is None or shipment["tracking_no"] != tracking_no:
        return {
            "order_id": None,
            "carrier": None,
            "tracking_no": tracking_no,
            "status": "查无此单",
            "current_location": None,
            "estimated_delivery": None,
            "traces": [],
        }
    return shipment


def list_customer_orders(customer_id: str) -> list[dict[str, object]]:
    """只读演示订单列表；同一顾客的编号和状态跨进程保持一致。"""
    base = _stable_random("customer-orders:" + customer_id).randint(10000, 99999)
    return [
        {**(order := _order_for_id(f"{base}{suffix}")), "sku": order["spec"]}
        for suffix in (3, 1, 2, 4, 8)
    ]


@tool("query_order", args_schema=OrderIdArgs)
def query_order(order_id: str) -> dict[str, object]:
    """查询订单状态、金额、商品、收货城市和物流单号。已发货或已签收订单的 tracking_no 可用于 query_logistics。"""

    return _order_for_id(order_id)


@tool("query_product", args_schema=ProductIdArgs)
def query_product(product_id: str) -> dict[str, object]:
    """仅查询 P1000 这类演示商品编号的价格、库存和基本信息。MH- 系列型号的规格和使用维护必须用 query_faq 查询。"""

    return _product_for_id(product_id)


@tool("query_logistics", args_schema=TrackingNoArgs)
def query_logistics(tracking_no: str) -> dict[str, object]:
    """按物流单号查询承运商、物流状态、当前位置、预计送达时间和轨迹；物流单号来自 query_order，不能传订单号。"""

    return _logistics_for_tracking_no(tracking_no)


@tool("query_faq", args_schema=FaqArgs)
def query_faq(
    keyword: str, knowledge: Annotated[KnowledgeBase, InjectedToolArg], category: str | None = None
) -> list[dict[str, object]]:
    """按关键词查询店铺常见问题。传入顾客本轮完整问题，不丢失型号与条件。"""

    return knowledge.search(keyword, category=category) if category else knowledge.search(keyword)


@tool("create_ticket", args_schema=TicketArgs)
def create_ticket_tool(
    description: str,
    ticket_type: RequestType,
    database: Annotated[Database, InjectedToolArg],
    conversation_id: Annotated[str, InjectedToolArg],
) -> dict[str, str]:
    """仅在顾客明确要求且补齐问题描述和工单类型后申请建单；前端确认后才创建并返回工单号，不代表转人工。"""

    return create_ticket(
        database,
        conversation_id=conversation_id,
        description=description,
        ticket_type=ticket_type.value,
    )
