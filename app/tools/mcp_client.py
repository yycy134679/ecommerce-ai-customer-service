"""MCP 工具现问现拿；权限和物流字段翻译由本地规则决定。"""
import asyncio
import logging

from langchain_mcp_adapters.client import MultiServerMCPClient

from .registry import ToolSpec

logger = logging.getLogger(__name__)
READ_SERVERS = frozenset({"logistics", "aftersales"})


def format_logistics(data):
    if not isinstance(data, dict):
        return data
    values = dict(data)
    code = values.pop("status_code", None)
    if code:
        values["status"] = {"TRANSIT": "运输中", "DELIVERED": "已签收", "NOT_FOUND": "查无此单"}.get(code, "状态未知")
    return values


class MCPDiscovery:
    def __init__(self, settings):
        self.timeout = settings.mcp_tool_timeout_seconds
        connections = {}
        for name, url in (("logistics", settings.mcp_logistics_url), ("aftersales", settings.mcp_aftersales_url)):
            if url:
                connections[name] = {"transport": "streamable_http", "url": url}
        self.client = MultiServerMCPClient(connections, handle_tool_errors=False)
        self.servers = tuple(connections)

    async def fetch(self):
        async def fetch_server(name):
            try:
                tools = await asyncio.wait_for(self.client.get_tools(server_name=name), self.timeout)
                return [ToolSpec(tool, tool.description or tool.name, source="mcp", mcp_server=name,
                                 permission="read" if name in READ_SERVERS and tool.name.startswith("query_") else "deny",
                                 timeout=self.timeout,
                                 format_result=format_logistics if name == "logistics" and tool.name == "query_logistics" else None)
                        for tool in tools]
            except Exception as exc:
                logger.warning("MCP 工具发现失败 server=%s error=%s", name, type(exc).__name__)
                return []
        batches = await asyncio.gather(*(fetch_server(name) for name in self.servers))
        return [spec for batch in batches for spec in batch]
