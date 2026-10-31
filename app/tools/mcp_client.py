"""MCP 工具现问现拿；权限和物流字段翻译由本地规则决定。"""
import asyncio
import logging
from dataclasses import dataclass

from langchain_mcp_adapters.client import MultiServerMCPClient

from .registry import ToolSpec

logger = logging.getLogger(__name__)
READ_SERVERS = frozenset({"logistics", "aftersales"})


@dataclass(frozen=True)
class DiscoveryError:
    server: str
    error_type: str


class DiscoveredTools(list):
    """保持列表接口，同时把各服务的发现故障带回注册中心。"""

    def __init__(self, items=(), errors=()):
        super().__init__(items)
        self.errors = tuple(errors)


def _error_type(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        names = sorted({_error_type(item) for item in exc.exceptions})
        return "/".join(names) or "ExceptionGroup"
    return type(exc).__name__


def format_logistics(data):
    if not isinstance(data, dict):
        return data
    values = dict(data)
    code = values.pop("status_code", None)
    if code:
        values["status"] = {"TRANSIT": "运输中", "PICKED_UP": "已揽件", "IN_TRANSIT": "运输中", "DELIVERING": "派送中", "DELIVERED": "已签收", "NOT_FOUND": "查无此单"}.get(code, "状态未知")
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
                # 徽标只显示 annotations.title 短标题；description 是给模型的完整说明。
                specs = [ToolSpec(tool, (tool.metadata or {}).get("title") or tool.name, source="mcp", mcp_server=name,
                                  permission="read" if name in READ_SERVERS and tool.name.startswith("query_") else "deny",
                                  timeout=self.timeout,
                                  format_result=format_logistics if name == "logistics" and tool.name == "query_logistics" else None)
                         for tool in tools]
                return specs, None
            except Exception as exc:
                logger.warning("MCP 工具发现失败 server=%s error=%s", name, _error_type(exc))
                return [], DiscoveryError(server=name, error_type=_error_type(exc))
        batches = await asyncio.gather(*(fetch_server(name) for name in self.servers))
        return DiscoveredTools(
            [spec for specs, _ in batches for spec in specs],
            [error for _, error in batches if error is not None],
        )
