from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.tools import BaseTool

from ..db.database import Database
from .actions import suggest_actions
from .business import (
    create_ticket_tool,
    query_faq,
    query_logistics,
    query_order,
    query_product,
)


@dataclass(frozen=True)
class ToolSpec:
    tool: BaseTool
    label: str
    retryable: bool = True
    requires: frozenset[str] = field(default_factory=frozenset)

    @property
    def name(self) -> str:
        return self.tool.name


class ToolRegistry:
    """聊天流程只通过这里取得工具和执行工具。"""

    def __init__(self, specs: list[ToolSpec]) -> None:
        self._specs = {spec.name: spec for spec in specs}

    @property
    def tools(self) -> list[BaseTool]:
        return [spec.tool for spec in self._specs.values()]

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def label(self, name: str) -> str:
        spec = self._specs.get(name)
        return spec.label if spec else name

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())


def build_registry(database: Database) -> ToolRegistry:
    return ToolRegistry(
        [
            ToolSpec(query_order, "查订单"),
            ToolSpec(query_product, "查商品"),
            ToolSpec(query_logistics, "查物流"),
            ToolSpec(query_faq, "查常见问题", requires=frozenset({"knowledge"})),
            ToolSpec(suggest_actions, "操作建议", retryable=False),
            ToolSpec(
                create_ticket_tool,
                "建工单",
                retryable=False,
                requires=frozenset({"database", "conversation_id"}),
            ),
        ]
    )
