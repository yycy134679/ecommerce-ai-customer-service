import os
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from app.tools.business import _stable_random

mcp = FastMCP("售后查询", host="127.0.0.1", port=int(os.getenv("MCP_PORT", "8102")), stateless_http=True, json_response=True)
OrderId = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9]+$")]


@mcp.tool()
def query_warranty(order_id: OrderId) -> dict:
    """按订单号查询是否在保，返回演示保修状态。"""
    return {"order_id": order_id, "in_warranty": _stable_random("warranty:" + order_id).choice([True, False]),
            "warranty_period": "一年"}


@mcp.tool()
def query_return_status(order_id: OrderId) -> dict:
    """按订单号查询退货办理进度。"""
    return {"order_id": order_id, "status": _stable_random("return:" + order_id).choice(["未查到退货申请", "等待寄回", "仓库验收中", "退款处理中", "已完成"])}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
