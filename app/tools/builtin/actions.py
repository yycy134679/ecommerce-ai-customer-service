from ..actions import suggest_actions
from ..registry import ToolSpec


def register(registry):
    registry.register(ToolSpec(suggest_actions, "操作建议", retryable=False))
