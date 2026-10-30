import os
import random
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("售后查询", host="127.0.0.1", port=int(os.getenv("MCP_PORT", "8102")), stateless_http=True, json_response=True)
OrderId = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9]+$")]


@mcp.tool()
def query_warranty(order_id: OrderId) -> dict:
    """按订单号查询是否在保，返回演示保修状态。"""
    rng = random.Random(f"warranty:{order_id}")
    code = rng.choice(["IN_WARRANTY", "EXPIRED"])
    until = f"2026-{rng.randint(8, 12):02d}-{rng.randint(1, 28):02d}"
    return {"order_id": order_id, "warranty_code": code, "warranty_until": until,
            "policy_ref": "AS-POLICY-07", "in_warranty": code == "IN_WARRANTY"}


@mcp.tool()
def query_return_status(order_id: OrderId) -> dict:
    """按订单号查询退货办理进度。"""
    rng = random.Random(f"return:{order_id}")
    code = rng.choice(["AUDITING", "RETURNING", "REFUNDED", "NONE"])
    return {"order_id": order_id, "return_code": code,
            "updated_at": f"2026-07-{rng.randint(1, 16):02d} 10:00",
            "status": {"AUDITING": "审核中", "RETURNING": "退货中", "REFUNDED": "已退款", "NONE": "无退货记录"}[code]}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
