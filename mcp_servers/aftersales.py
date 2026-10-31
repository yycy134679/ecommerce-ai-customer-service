import os
import random
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

mcp = FastMCP("售后查询", host="127.0.0.1", port=int(os.getenv("MCP_PORT", "8102")), stateless_http=True, json_response=True)
OrderId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9]+$",
        description="订单号，例如 1001；只能使用顾客提供、订单选择器选定或对话中已经查询确认的订单号，不要猜测或虚构。",
    ),
]


@mcp.tool(annotations=ToolAnnotations(title="查保修"))
def query_warranty(order_id: OrderId) -> dict:
    (
        "按订单号查询演示保修状态。"
        "返回 warranty_code（IN_WARRANTY 或 EXPIRED）、in_warranty、warranty_until（演示日期）和 policy_ref；"
        "结果按订单号可复现，属于独立演示查询，不读取真实保修、订单或工单记录。"
        "查询结果只说明演示保修状态，不代表真实保修资格；具体保修政策以知识库为准。只读，无副作用。"
    )
    rng = random.Random(f"warranty:{order_id}")
    code = rng.choice(["IN_WARRANTY", "EXPIRED"])
    until = f"2026-{rng.randint(8, 12):02d}-{rng.randint(1, 28):02d}"
    return {"order_id": order_id, "warranty_code": code, "warranty_until": until,
            "policy_ref": "AS-POLICY-07", "in_warranty": code == "IN_WARRANTY"}


@mcp.tool(annotations=ToolAnnotations(title="查退货进度"))
def query_return_status(order_id: OrderId) -> dict:
    (
        "按订单号查询演示退货进度。"
        "返回 return_code、status（AUDITING 审核中、RETURNING 退货中、REFUNDED 已退款、NONE 无退货记录）和 updated_at；"
        "结果按订单号可复现，属于独立演示查询，不读取真实退款、退货或工单记录。"
        "REFUNDED 只表示演示状态，不表示顾客已经完成退款或收到款项；"
        "NONE 不表示顾客没有提交过申请。只读，无副作用。"
    )
    rng = random.Random(f"return:{order_id}")
    code = rng.choice(["AUDITING", "RETURNING", "REFUNDED", "NONE"])
    return {"order_id": order_id, "return_code": code,
            "updated_at": f"2026-07-{rng.randint(1, 16):02d} 10:00",
            "status": {"AUDITING": "审核中", "RETURNING": "退货中", "REFUNDED": "已退款", "NONE": "无退货记录"}[code]}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
