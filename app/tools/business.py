from __future__ import annotations

import base64
import binascii
import hashlib
import random
from datetime import datetime, timedelta
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..repositories.tickets import create_ticket
from ..schemas import RequestType


PRODUCTS = [
    "智能猫砂盆", "猫粮 5kg", "猫爬架", "自动饮水机",
]

LEGACY_PRODUCTS = [
    ("云朵卫衣", "奶油白 / M", 199.0), ("轻羽冲锋衣", "雾灰 / L", 459.0),
    ("棉感针织衫", "燕麦色 / S", 239.0), ("直筒牛仔裤", "深蓝 / 30", 299.0),
    ("羊毛围巾", "驼色 / 均码", 129.0), ("帆布托特包", "米白 / 均码", 89.0),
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
    product_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9]+$",
        description="商品编号，例如 P1001；MH- 开头的型号请改用 product_name 传入",
    )
    product_name: str | None = Field(default=None, min_length=1, max_length=255, description="商品名称，例如猫粮")

    @model_validator(mode="after")
    def require_product(self):
        if not self.product_id and not self.product_name:
            raise ValueError("请输入商品编号或名称")
        return self


class TrackingNoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tracking_no: str = Field(
        min_length=8,
        max_length=58,
        pattern=rf"^(?:{TRACKING_PREFIX}[A-Za-z0-9_-]{{6,55}}|SF[0-9]{{12}})$",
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
    name = PRODUCTS[index]
    return _product_for_name(name, product_id=product_id if product_id.startswith("P") else f"P{1000 + index}")


def _product_for_name(name: str, product_id: str | None = None) -> dict[str, object]:
    rng = random.Random(f"product:{name}")
    price = rng.randint(20, 999)
    stock = rng.randint(0, 500)
    spec = rng.choice(["标准装", "家庭装", "试用装"])
    return {
        "product_id": product_id,
        "product_name": name,
        "name": name,
        "spec": spec,
        "price": price,
        "stock": stock,
    }


def _legacy_base_order_for_id(order_id: str) -> dict[str, object]:
    """演示用订单数据：按订单号生成，不包含物流单号。"""

    rng = _stable_random(order_id)
    last = order_id[-1]
    status = (
        STATUS_BY_DIGIT[int(last)]
        if last.isdigit()
        else rng.choice(["待付款", "待发货", "已发货", "已签收", "已取消"])
    )
    product_index = rng.randrange(len(LEGACY_PRODUCTS))
    product_id = f"P{1000 + product_index}"
    name, spec, price = LEGACY_PRODUCTS[product_index]
    product = {"name": name, "spec": spec, "price": price}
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
    """按订单号生成演示数据，并保持订单与物流状态一致。"""
    rng = random.Random(f"order:{order_id}")
    status = rng.choice(["待付款", "已付款", "已发货", "已签收"])
    amount = rng.randint(50, 2000)
    created_at = f"2026-07-{rng.randint(1, 12):02d} 10:00"
    names = PRODUCTS
    name = rng.choice(names)
    tracking_no = f"SF{rng.randint(10**11, 10**12 - 1)}"
    if order_id == "1001":
        status = "已发货"
    if status in {"已发货", "已签收"}:
        status = "已签收" if _logistics_for_tracking_no(tracking_no)["status"] == "已签收" else "已发货"
    else:
        tracking_no = None
    return {"order_id": order_id, "status": status, "amount": amount, "created_at": created_at,
            "product": name, "product_name": name, "product_id": f"P{1000 + names.index(name)}",
            "spec": "", "quantity": None, "shipping_city": None, "currency": "CNY",
            "tracking_no": tracking_no}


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
    return _shipment_for_order(_legacy_base_order_for_id(order_id))


def _logistics_for_tracking_no(tracking_no: str) -> dict[str, object]:
    if tracking_no.startswith("SF") and len(tracking_no) == 14 and tracking_no[2:].isdigit():
        rng = random.Random(f"logistics:{tracking_no}")
        code = rng.choice(["PICKED_UP", "IN_TRANSIT", "DELIVERING", "DELIVERED"])
        city = rng.choice(["深圳", "广州", "杭州", "上海", "成都"])
        status = {"PICKED_UP": "已揽件", "IN_TRANSIT": "运输中", "DELIVERING": "派送中", "DELIVERED": "已签收"}[code]
        description = {
            "PICKED_UP": f"{city}分拨中心 已发出",
            "IN_TRANSIT": f"{city}分拨中心 已发出",
            "DELIVERING": f"{city} 正在派送",
            "DELIVERED": f"{city} 已签收",
        }[code]
        trace = [description]
        return {"tracking_no": tracking_no, "status_code": code, "status": status,
                "current_city": city, "current_location": city, "trace": trace,
                "traces": [{"description": item} for item in trace], "carrier_code": "SF-EXP-01"}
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
    """按原项目的顾客种子生成演示订单，并保留当前选单字段。"""
    rng = random.Random(f"user_orders:{customer_id}")
    ids = ["1001", "2002"]
    for _ in range(rng.randint(2, 4)):
        order_id = str(rng.randint(1000, 9999))
        if order_id not in ids:
            ids.append(order_id)
    return [
        {**(order := _order_for_id(order_id)), "sku": order["spec"]}
        for order_id in ids
    ]


def owns_demo_order(customer_id: str, order_id: str) -> bool:
    """演示订单只属于当前演示顾客；空身份不允许查询。"""
    return bool(customer_id and order_id) and any(
        item["order_id"] == order_id for item in list_customer_orders(customer_id)
    )


@tool("query_order", args_schema=OrderIdArgs)
def query_order(order_id: str) -> dict[str, object]:
    """查询演示订单的状态、金额、商品和物流单号。"""

    return _order_for_id(order_id)


@tool("query_product", args_schema=ProductIdArgs)
def query_product(product_id: str | None = None, product_name: str | None = None) -> dict[str, object]:
    """按商品名称或 P1000 这类演示编号查询价格、库存和规格。"""
    return _product_for_name(product_name) if product_name else _product_for_id(product_id)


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
    order_id: Annotated[str | None, InjectedToolArg] = None,
) -> dict[str, str]:
    """顾客明确要求且问题描述和工单类型齐全时调用；系统先展示预览，顾客确认后才创建工单并返回工单号。"""

    return create_ticket(
        database,
        conversation_id=conversation_id,
        description=description,
        ticket_type=ticket_type.value,
        order_id=order_id,
    )
