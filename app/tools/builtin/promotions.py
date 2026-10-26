from langchain_core.tools import tool
from ..registry import ToolSpec


@tool
def query_promotions() -> dict:
    """查询本店当前优惠活动，返回演示活动信息。"""
    return {"activities": [{"name": "满额包邮", "description": "实付满 99 元包邮"}]}


def register(registry):
    registry.register(ToolSpec(query_promotions, "查优惠"))
