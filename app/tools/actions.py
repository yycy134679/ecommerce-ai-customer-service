from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field


ActionType = Literal["transfer_human", "create_ticket"]
AGENT_CONTROL_TOOL_NAMES = frozenset({"suggest_actions"})


class SuggestActionsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: list[ActionType] = Field(
        min_length=1,
        max_length=2,
        description="建议顾客选择的一个或两个动作",
    )


@tool("suggest_actions", args_schema=SuggestActionsArgs)
def suggest_actions(actions: list[ActionType]) -> dict[str, object]:
    """记录可选的转人工或建工单动作；只给顾客提供选择，不执行任何操作。"""

    return {
        "accepted": True,
        "actions": list(actions),
        "message": "操作建议已记录。请用一句话简要收尾，不要重复提议，也不要声称已经转人工或建单。",
    }
