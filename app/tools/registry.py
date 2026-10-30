from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from typing import Any, Callable

from jsonschema.validators import validator_for
from langchain_core.tools import BaseTool

from ..db.database import Database

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    tool: BaseTool
    label: str
    retryable: bool = True
    requires: frozenset[str] = field(default_factory=frozenset)
    permission: str = "read"
    source: str = "builtin"
    mcp_server: str | None = None
    timeout: float | None = None
    format_result: Callable[[Any], Any] | None = None
    excluded_routes: frozenset[str] = field(default_factory=frozenset)
    customer_order_guard: bool = False

    def __post_init__(self):
        if self.permission not in {"read", "write", "deny"}:
            raise ValueError("工具权限必须是 read、write 或 deny")
        if self.source not in {"builtin", "mcp"}:
            raise ValueError("工具来源必须是 builtin 或 mcp")
        if not self.name or not self.description:
            raise ValueError("工具必须提供名称和用途描述")
        validator_for(self.json_schema).check_schema(self.json_schema)

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description

    @property
    def json_schema(self) -> dict:
        schema = self.tool.args_schema
        if isinstance(schema, dict):
            return schema
        return self.tool.tool_call_schema.model_json_schema()


class ToolRegistry:
    """内置登记长期保留；MCP 每次发现生成本次调用的独立快照。"""

    def __init__(self, specs: list[ToolSpec] | None = None, *, discover=None,
                 discovery_errors=()) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self.discover = discover
        self.discovery_errors = tuple(discovery_errors)
        for spec in specs or []:
            self.register(spec)

    def register(self, spec: ToolSpec) -> bool:
        if spec.name in self._specs:
            logger.warning("跳过重名工具：%s source=%s server=%s", spec.name, spec.source, spec.mcp_server)
            return False
        self._specs[spec.name] = spec
        return True

    async def refreshed(self) -> ToolRegistry:
        specs = self.specs()
        discovery_errors = ()
        if self.discover is not None:
            discovered = await self.discover()
            specs = [spec for spec in specs if spec.source == "builtin"] + list(discovered)
            discovery_errors = tuple(getattr(discovered, "errors", ()))
        return ToolRegistry(specs, discovery_errors=discovery_errors)

    @property
    def tools(self) -> list[BaseTool]:
        return [spec.tool for spec in self._specs.values()]

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def label(self, name: str) -> str:
        spec = self.get(name)
        return spec.label if spec else name

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def allowed_names(self, route: str | None) -> tuple[str, ...]:
        if route not in {"知识类", "业务数据类", "退款售后"}:
            return ()
        return tuple(spec.name for spec in self.specs()
                     if spec.permission != "deny" and route not in spec.excluded_routes
                     and (spec.permission != "write" or route == "业务数据类"))


def build_registry(database: Database, settings=None) -> ToolRegistry:
    from . import builtin
    registry = ToolRegistry()
    for module in sorted(pkgutil.iter_modules(builtin.__path__), key=lambda item: item.name):
        importlib.import_module(f"{builtin.__name__}.{module.name}").register(registry)
    if settings is not None:
        from .mcp_client import MCPDiscovery
        registry.discover = MCPDiscovery(settings).fetch
    return registry
