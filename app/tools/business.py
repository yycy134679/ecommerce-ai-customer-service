from __future__ import annotations

import hashlib
import random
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

class OrderIdArgs(BaseModel):
    order_id: str = Field(
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9]+$",
        description=(
            "订单号，例如 1001；只能使用顾客本轮提供、订单选择器选定或此前已查询确认的订单号；"
            "订单必须属于当前顾客，不要猜测或虚构。"
        ),
    )


class ProductIdArgs(BaseModel):
    product_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9]+$",
        description=(
            "演示商品编号，例如 P1000；通常取自 query_order 返回的 product_id。"
            "MH- 开头的型号请作为 product_name 传入，不要填在这里。"
        ),
    )
    product_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description=(
            "商品名称或 MH- 型号，例如猫粮、MH-LP100；顾客按名称询问价格或库存时使用。"
            "同时传入 product_name 和 product_id 时按名称查询，通常只提供其中一个。"
        ),
    )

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
        pattern=r"^SF[0-9]{12}$",
        description=(
            "物流单号，必须使用 query_order 返回的 tracking_no；订单号不能代替物流单号。"
        ),
    )


class FaqArgs(BaseModel):
    keyword: str = Field(
        min_length=1,
        max_length=8000,
        description=(
            "顾客本轮完整原话，保留型号、数字和条件；查询理解在检索模块内部完成。"
        ),
    )
    category: str | None = Field(
        default=None,
        max_length=255,
        description="明确已知的知识品类，精确匹配；不确定时省略，省略后检索全部分类。",
    )


class TicketArgs(BaseModel):
    description: str = Field(
        min_length=1,
        pattern=r"\S",
        max_length=500,
        description=(
            "用一段话概括顾客的问题和诉求，包含商品、订单号、问题现象和已确认的条件；"
            "不要加入顾客没有提供的事实。"
        ),
    )
    ticket_type: RequestType = Field(
        description=(
            "工单类型：退货退款、仅退款、换货、补发、维修、投诉、咨询、其他；"
            "选择最贴近顾客明确诉求的一项。退货退款、仅退款、换货、补发和维修需要关联有效订单。"
        )
    )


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
    raise ValueError("物流单号格式必须为 SF 加十二位数字")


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
    (
        "查询演示订单的状态、金额、商品、数量、下单时间和物流单号。"
        "order_id 只能来自顾客提供、订单选择器选定或此前确认的订单，订单必须属于当前顾客；不要用商品编号代替。"
        "返回按订单号可复现的演示数据，不代表真实交易，其中 status 为待付款、已付款、已发货或已签收，tracking_no 可能为空。"
        "需要物流轨迹时，把 tracking_no 交给 query_logistics；product_id 可交给 query_product。"
        "只读，不改变订单状态和金额。"
    )

    return _order_for_id(order_id)


@tool("query_product", args_schema=ProductIdArgs)
def query_product(product_id: str | None = None, product_name: str | None = None) -> dict[str, object]:
    (
        "查询演示商品的价格、库存和包装规格。"
        "product_id 取自 query_order 返回的 product_id，product_name 取自顾客原话；"
        "同时提供两者时按 product_name 查询，通常只提供其中一个。"
        "返回 price、stock 和 spec，按名称查询时 product_id 可能为空；"
        "spec 为演示包装规格（标准装、家庭装、试用装），不能替代 MH 型号的技术参数。"
        "顾客询问 MH 型号的价格或库存时可以按名称查询；"
        "技术参数、使用方法和维护要求使用本轮知识证据，仅在本轮绑定 query_faq 且需要补查时调用 query_faq。"
        "价格和库存均为演示数据，只读，不修改商品资料或库存。"
    )
    return _product_for_name(product_name) if product_name else _product_for_id(product_id)


@tool("query_logistics", args_schema=TrackingNoArgs)
def query_logistics(tracking_no: str) -> dict[str, object]:
    (
        "按物流单号查询演示物流的承运商、状态、当前位置、预计送达时间和轨迹。"
        "tracking_no 必须来自 query_order 返回的 tracking_no，不能用订单号代替。"
        "返回的 status 可能是已揽件、运输中、派送中、已签收或查无此单；"
        "数据按物流单号可复现，属于演示数据，不代表承运商实时轨迹或真实送达承诺。"
        "查无此单时只能说明没有查到，不要推测包裹位置。只读，无副作用。"
    )

    return _logistics_for_tracking_no(tracking_no)


@tool("query_faq", args_schema=FaqArgs)
def query_faq(
    keyword: str, knowledge: Annotated[KnowledgeBase, InjectedToolArg], category: str | None = None
) -> list[dict[str, object]]:
    (
        "查询店铺知识库中的政策、商品技术参数和常见问题。"
        "keyword 传顾客本轮完整原话，保留型号、数字和条件；"
        "category 只在明确知道品类时填写，否则省略。"
        "返回命中的知识块，通常包含 question、answer 和 category，空列表表示没有命中。"
        "MH 型号的规格、使用方法和维护要求以本工具的 answer 为准。只读，无副作用。"
    )

    return knowledge.search(keyword, category=category) if category else knowledge.search(keyword)


@tool("create_ticket", args_schema=TicketArgs)
def create_ticket_tool(
    description: str,
    ticket_type: RequestType,
    database: Annotated[Database, InjectedToolArg],
    conversation_id: Annotated[str, InjectedToolArg],
    order_id: Annotated[str | None, InjectedToolArg] = None,
) -> dict[str, str]:
    (
        "顾客明确要求建工单，且问题描述和工单类型齐全时调用。"
        "系统会在任何写入之前展示预览，只有顾客确认后才创建一张待处理工单并返回 ticket_no；取消或未确认不会创建。"
        "需要关联订单时，订单号由系统按当前顾客已选定的有效订单注入，调用参数不提供也不能替换订单号。"
        "create_ticket 发起需要顾客预览确认的建单申请；suggest_actions 只记录给顾客看的入口建议，建议本身不会建单。"
        "只写入一张工单，不转人工，也不提交退款或改变订单状态；只有返回 ticket_no 才能告知顾客建单成功。"
    )

    return create_ticket(
        database,
        conversation_id=conversation_id,
        description=description,
        ticket_type=ticket_type.value,
        order_id=order_id,
    )
