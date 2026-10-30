from ..business import create_ticket_tool
from ..registry import ToolSpec


def register(registry):
    registry.register(ToolSpec(create_ticket_tool, "建工单", retryable=False, permission="write",
                               requires=frozenset({"database", "conversation_id", "order_id"})))
