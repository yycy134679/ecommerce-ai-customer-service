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
        description=(
            "要给顾客展示的动作按钮，选择 1 到 3 个：refund_form 展示退款申请表单，"
            "仅在订单已确定且资格检查允许时保留；transfer_human 展示转人工演示；"
            "create_ticket 展示建工单入口。这里只记录建议，不执行退款、转接或建单。"
        ),
    )


@tool("suggest_actions", args_schema=SuggestActionsArgs)
def suggest_actions(actions: list[ActionType]) -> dict[str, object]:
    (
        "记录本轮展示给顾客的动作建议，不执行任何操作。"
        "actions 只能取 refund_form、transfer_human、create_ticket；"
        "退款表单按已确定订单和资格检查结果决定是否保留，转人工仅为页面演示，"
        "建工单入口需要顾客另行明确要求并完成预览确认。"
        "返回 accepted 表示建议已记录，不表示动作已经执行。"
        "收尾时不要声称已经转人工、已经建单或已经提交退款。"
    )

    return {
        "accepted": True,
        "actions": list(actions),
        "message": "操作建议已记录。请用一句话简要收尾，不要重复提议，也不要声称已经转人工或建单。",
    }
