from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool


DEFAULT_MAX_STEPS = 6
READ_ONLY_TOOL_NAMES = frozenset({"query_order", "query_product", "query_logistics"})

SYSTEM_PROMPT = """你是 MewHelp 售后客服的只读演示 Agent。
只使用已绑定的查订单、查商品、查物流工具。
查询物流必须先调用 query_order 取得 tracking_no，再把该单号交给 query_logistics；
订单号不能代替物流单号。缺少订单号、商品编号或物流单号时，直接向顾客追问并结束本轮。
工具结果返回后，再决定是否调用下一个工具；不要重复相同的工具调用。
信息足够后用中文直接回答顾客，不要描述工具调用过程。"""


@dataclass(frozen=True)
class ToolRun:
    name: str
    arguments: dict[str, Any]
    ok: bool
    result: Any = None
    error: str | None = None


@dataclass(frozen=True)
class ReActRound:
    index: int
    model_text: str
    requested_calls: tuple[dict[str, Any], ...]
    tool_runs: tuple[ToolRun, ...]
    continuing: bool
    reason: str


@dataclass(frozen=True)
class BareReActResult:
    rounds: tuple[ReActRound, ...]
    stop_reason: str
    final_answer: str


def _normalise_calls(message: AIMessage, step: int) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for index, raw in enumerate(message.tool_calls):
        name = str(raw.get("name") or "")
        if not name:
            continue
        args = raw.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        calls.append(
            {
                "id": str(raw.get("id") or f"call_{step}_{index}"),
                "name": name,
                "args": args,
            }
        )
    return calls


async def _execute_tool(
    tools_by_name: dict[str, BaseTool], call: dict[str, Any]
) -> ToolRun:
    tool = tools_by_name.get(call["name"])
    if tool is None:
        return ToolRun(
            name=call["name"],
            arguments=call["args"],
            ok=False,
            error="没有绑定这个工具",
        )
    try:
        result = await asyncio.to_thread(tool.invoke, call["args"])
    except Exception as exc:
        return ToolRun(
            name=call["name"],
            arguments=call["args"],
            ok=False,
            error=f"工具执行失败：{exc}",
        )
    return ToolRun(
        name=call["name"],
        arguments=call["args"],
        ok=True,
        result=result,
    )


def _tool_content(run: ToolRun) -> str:
    payload = {"ok": True, "data": run.result} if run.ok else {"ok": False, "error": run.error}
    return json.dumps(payload, ensure_ascii=False, default=str)


def _call_signatures(calls: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(
        json.dumps(
            {"name": call["name"], "args": call["args"]},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        for call in calls
    )


def _calls_for_people(calls: list[dict[str, Any]]) -> str:
    return "、".join(
        f"{call['name']}({json.dumps(call['args'], ensure_ascii=False)})"
        for call in calls
    )


def format_round(round_: ReActRound) -> str:
    """把一轮模型决策、工具执行和下一步状态排成便于扫读的文本。"""

    lines = [f"[第 {round_.index} 轮]"]
    model_text = round_.model_text.strip()
    lines.append(f"模型输出：{model_text or '（无文字，直接选择工具）'}")
    if not round_.requested_calls:
        lines.append("工具调用：无")
        lines.append("工具结果：无（直接回答或追问）")
    else:
        lines.append("工具调用：" + "、".join(call["name"] for call in round_.requested_calls))
        for call in round_.requested_calls:
            arguments = json.dumps(call["args"], ensure_ascii=False, default=str)
            lines.append(f"参数（{call['name']}）：{arguments}")
        if not round_.tool_runs:
            lines.append("工具结果：未执行")
        for run in round_.tool_runs:
            payload = (
                {"ok": True, "data": run.result}
                if run.ok
                else {"ok": False, "error": run.error}
            )
            lines.append(
                f"工具结果（{run.name}）："
                + json.dumps(payload, ensure_ascii=False, default=str)
            )
    state = "继续" if round_.continuing else "停止"
    lines.append(f"状态：{state}（{round_.reason}）")
    return "\n".join(lines)


async def run_bare_react(
    *,
    model: BaseChatModel,
    tools: tuple[BaseTool, ...],
    question: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    on_round: Callable[[ReActRound], None] | None = None,
) -> BareReActResult:
    """运行不依赖 LangGraph 的只读 ReAct 循环。"""

    if not 1 <= max_steps <= DEFAULT_MAX_STEPS:
        raise ValueError(
            f"max_steps 必须在 1 到 {DEFAULT_MAX_STEPS} 之间，当前为 {max_steps}"
        )
    invalid_names = sorted({tool.name for tool in tools} - READ_ONLY_TOOL_NAMES)
    if invalid_names:
        raise ValueError(
            "裸 ReAct 演示只允许绑定只读工具 query_order、query_product、query_logistics；"
            f"收到：{', '.join(invalid_names)}"
        )

    bound = model.bind_tools(list(tools))
    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]
    tools_by_name = {tool.name: tool for tool in tools}
    rounds: list[ReActRound] = []
    previous_signatures: tuple[str, ...] | None = None

    def record(round_: ReActRound) -> None:
        rounds.append(round_)
        if on_round is not None:
            on_round(round_)

    for step in range(1, max_steps + 1):
        response = await bound.ainvoke(messages)
        calls = _normalise_calls(response, step)
        text = str(response.content or "")

        if not calls:
            answer = text.strip() or "模型没有返回文字，本轮结束。"
            record(
                ReActRound(
                    index=step,
                    model_text=text,
                    requested_calls=(),
                    tool_runs=(),
                    continuing=False,
                    reason="模型未调用工具，已收敛",
                )
            )
            return BareReActResult(tuple(rounds), "no_tool_calls", answer)

        current_signatures = _call_signatures(calls)
        if current_signatures == previous_signatures:
            reason = (
                f"连续两轮请求相同的工具调用：{_calls_for_people(calls)}；"
                "已停止，避免死循环"
            )
            record(
                ReActRound(
                    index=step,
                    model_text=text,
                    requested_calls=tuple(calls),
                    tool_runs=(),
                    continuing=False,
                    reason=reason,
                )
            )
            return BareReActResult(
                tuple(rounds),
                "repeated_tool_call",
                "检测到模型连续重复相同的工具调用，本次演示已停止。",
            )

        executed: list[ToolRun] = []
        for call in calls:
            executed.append(await _execute_tool(tools_by_name, call))
        runs = tuple(executed)
        messages.append(AIMessage(content=text, tool_calls=calls))
        messages.extend(
            ToolMessage(content=_tool_content(run), tool_call_id=call["id"])
            for call, run in zip(calls, runs)
        )
        reached_limit = step >= max_steps
        record(
            ReActRound(
                index=step,
                model_text=text,
                requested_calls=tuple(calls),
                tool_runs=runs,
                continuing=not reached_limit,
                reason=(
                    f"已达到最多 {max_steps} 步上限，未得到最终回答"
                    if reached_limit
                    else "工具结果已回灌模型，继续判断"
                ),
            )
        )
        if reached_limit:
            return BareReActResult(
                tuple(rounds),
                "step_limit",
                f"已达到最多 {max_steps} 步，本次查询未完成。",
            )
        previous_signatures = current_signatures

    return BareReActResult(
        tuple(rounds),
        "step_limit",
        f"已达到最多 {max_steps} 步，本次查询未完成。",
    )


def main() -> None:
    """命令行入口：读取问题、装配现有模型和只读工具，并逐轮打印。"""

    parser = argparse.ArgumentParser(
        description="手写只读 ReAct 循环演示：模型决策、执行工具、回灌结果。"
    )
    parser.add_argument("question", help="顾客问题，例如：订单 1001 的物流到哪了？")
    parser.add_argument(
        "--max-steps",
        type=int,
        choices=range(1, DEFAULT_MAX_STEPS + 1),
        default=DEFAULT_MAX_STEPS,
        help="最多模型决策步数（1-6，默认 6）",
    )
    args = parser.parse_args()

    from app.config import load_settings
    from app.model import build_chat_model
    from app.tools.business import query_logistics, query_order, query_product

    result = asyncio.run(
        run_bare_react(
            model=build_chat_model(load_settings()),
            tools=(query_order, query_product, query_logistics),
            question=args.question,
            max_steps=args.max_steps,
            on_round=lambda round_: print(format_round(round_), flush=True),
        )
    )
    print(f"\n最终回答：{result.final_answer}")


if __name__ == "__main__":
    main()
