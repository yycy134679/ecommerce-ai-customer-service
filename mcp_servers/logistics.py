import asyncio
import os
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from app.tools.business import _logistics_for_tracking_no

mcp = FastMCP("物流查询", host="127.0.0.1", port=int(os.getenv("MCP_PORT", "8101")), stateless_http=True, json_response=True)


@mcp.tool()
async def query_logistics(tracking_no: Annotated[str, Field(min_length=8, max_length=58, pattern=r"^(?:TRK[A-Za-z0-9_-]{6,55}|SF[0-9]{12})$")]) -> dict:
    """按 query_order 返回的物流单号查询物流轨迹，不能用订单号代替。"""
    await asyncio.sleep(max(0, float(os.getenv("MOCK_DELAY_SECONDS", "0"))))
    data = dict(_logistics_for_tracking_no(tracking_no))
    status = data.pop("status")
    data["status_code"] = data.get("status_code") or {"运输中": "TRANSIT", "已签收": "DELIVERED"}.get(status, "NOT_FOUND")
    return data


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
