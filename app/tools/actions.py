from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field


ActionType = Literal["refund_form", "transfer_human", "create_ticket"]
AGENT_CONTROL_TOOL_NAMES = frozenset({"suggest_actions"})


class SuggestActionsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: list[ActionType] = Field(
        min_length=1,
        max_length=3,
        description="建议顾客选择的退款、转人工或建工单动作，不直接执行",
    )


@tool("suggest_actions", args_schema=SuggestActionsArgs)
def suggest_actions(actions: list[ActionType]) -> dict[str, object]:
    """记录退款表单、转人工或建工单建议，不执行任何操作。"""

    return {
        "accepted": True,
        "actions": list(actions),
        "message": "操作建议已记录。请用一句话简要收尾，不要重复提议，也不要声称已经转人工或建单。",
    }
