import asyncio
import os
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from app.tools.business import _logistics_for_tracking_no

mcp = FastMCP("物流查询", host="127.0.0.1", port=int(os.getenv("MCP_PORT", "8101")), stateless_http=True, json_response=True)


@mcp.tool(annotations=ToolAnnotations(title="查物流"))
async def query_logistics(tracking_no: Annotated[str, Field(
    min_length=8,
    max_length=58,
    pattern=r"^(?:TRK[A-Za-z0-9_-]{6,55}|SF[0-9]{12})$",
    description="物流单号，必须使用 query_order 返回的 tracking_no；订单号不能代替物流单号。",
)]) -> dict:
    (
        "按物流单号查询演示物流轨迹。"
        "tracking_no 必须来自 query_order 返回的 tracking_no，不能用订单号代替。"
        "工具原始结果使用 status_code（PICKED_UP、IN_TRANSIT、DELIVERING、DELIVERED、TRANSIT、NOT_FOUND），"
        "本地发现层会转换为中文 status（已揽件、运输中、派送中、已签收、查无此单，未知值显示为状态未知）后再交给模型。"
        "返回承运商、当前位置、预计送达时间和轨迹；部分单号会省略承运商或预计送达时间。"
        "数据按物流单号可复现，属于演示数据，不代表承运商的实时轨迹或真实送达承诺；"
        "查无此单时只能说明没有查到，不要推测包裹位置。只读，无副作用。"
    )
    await asyncio.sleep(max(0, float(os.getenv("MOCK_DELAY_SECONDS", "0"))))
    data = dict(_logistics_for_tracking_no(tracking_no))
    status = data.pop("status")
    data["status_code"] = data.get("status_code") or {"运输中": "TRANSIT", "已签收": "DELIVERED"}.get(status, "NOT_FOUND")
    return data


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
