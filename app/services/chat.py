from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from ..config import Settings
from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..prompts import chat_prompt
from ..repositories.conversations import ensure_conversation
from ..repositories.messages import (
    NewMessage,
    StoredMessage,
    append_messages,
    list_messages,
)
from ..tools.executor import ToolContext, execute_calls
from ..tools.registry import ToolRegistry
from .events import ChatEvent
from .trimming import trimmed_history


def _to_langchain(rows: list[StoredMessage]) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for row in rows:
        if row.role == "user":
            messages.append(HumanMessage(content=row.content))
        elif row.role == "assistant":
            calls = [
                {
                    "name": str(call.get("name") or ""),
                    "args": call.get("args") or {},
                    "id": str(call.get("id") or ""),
                    "type": "tool_call",
                }
                for call in row.tool_calls
                if call.get("name")
            ]
            messages.append(AIMessage(content=row.content, tool_calls=calls))
        elif row.role == "tool" and row.tool_call_id:
            messages.append(
                ToolMessage(content=row.content, tool_call_id=row.tool_call_id)
            )
    return messages


def _parse_args(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _tool_calls(message: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in getattr(message, "tool_calls", []) or []:
        name = str(raw.get("name") or "")
        if not name:
            continue
        call_id = str(raw.get("id") or "") or f"call_{uuid4().hex[:12]}"
        if call_id in seen:
            continue
        seen.add(call_id)
        calls.append(
            {"id": call_id, "name": name, "args": _parse_args(raw.get("args"))}
        )
    return calls


def _stored_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"id": call["id"], "name": call["name"], "args": call["args"]}
        for call in calls
    ]


def _tool_context(
    calls: list[dict[str, Any]], outcomes: list[Any], registry: ToolRegistry
) -> str:
    """把工具结果写成普通上下文，避免上游把工具协议当成待续写的正文。"""

    lines = [
        "本轮工具调用已经完成。请只依据下面的结果用自然语言回答顾客，"
        "不要再调用工具，也不要输出任何工具调用标记。"
    ]
    for index, (call, outcome) in enumerate(zip(calls, outcomes), start=1):
        lines.append(
            f"{index}. {registry.label(call['name'])}（{call['name']}）"
            f"参数 {json.dumps(call['args'], ensure_ascii=False)}："
            f"{outcome.as_tool_content()}"
        )
    return "\n".join(lines)


async def stream_turn(
    model: BaseChatModel,
    settings: Settings,
    database: Database,
    registry: ToolRegistry,
    session_id: str,
    message: str,
    history: list[BaseMessage] | None = None,
    knowledge: KnowledgeBase | None = None,
) -> AsyncIterator[ChatEvent]:
    """一轮对话：模型选工具，执行，回灌，最终回答流式产出。"""

    await asyncio.to_thread(ensure_conversation, database, session_id)
    yield ChatEvent("session", {"session_id": session_id})

    if history is None:
        rows = await asyncio.to_thread(list_messages, database, session_id)
        history = _to_langchain(rows)
    prompt_value = chat_prompt.invoke(
        {
            "shop_name": settings.shop_name,
            "history": trimmed_history(settings, history),
            "message": message,
        }
    )
    messages = prompt_value.to_messages()

    first_bound = model.bind_tools(registry.tools)
    first_text_parts: list[str] = []
    accumulated: Any = None
    async for chunk in first_bound.astream(messages):
        text = chunk.text
        if text:
            first_text_parts.append(text)
            yield ChatEvent("token", {"content": text})
        accumulated = chunk if accumulated is None else accumulated + chunk

    first_text = "".join(first_text_parts)
    calls = _tool_calls(accumulated)

    if not calls:
        await asyncio.to_thread(
            append_messages,
            database,
            session_id,
            [
                NewMessage("user", message),
                NewMessage("assistant", first_text),
            ],
        )
        yield ChatEvent("done", {})
        return

    for call in calls:
        yield ChatEvent(
            "tool_start",
            {
                "id": call["id"],
                "name": call["name"],
                "label": registry.label(call["name"]),
                "args": call["args"],
            },
        )

    context = ToolContext(
        database=database, conversation_id=session_id, knowledge=knowledge
    )
    outcomes_by_id: dict[str, Any] = {}
    async for outcome in execute_calls(
        registry,
        calls,
        context,
        timeout=settings.tool_timeout_seconds,
        max_retries=settings.tool_max_retries,
    ):
        outcomes_by_id[outcome.call_id] = outcome
        yield ChatEvent(
            "tool_end",
            {
                "id": outcome.call_id,
                "name": outcome.name,
                "ok": outcome.ok,
                "attempts": outcome.attempts,
            },
        )
    outcomes = [outcomes_by_id[call["id"]] for call in calls]

    context_message = SystemMessage(
        content=_tool_context(calls, outcomes, registry)
    )
    second_messages = messages[:-1] + [context_message] + [messages[-1]]
    # 第二次不交出工具：部分 OpenAI 兼容上游不识别 tool_choice="none"，
    # 会把工具调用写成正文标记。不绑定工具才能保证只收敛一次。
    final_parts: list[str] = []
    async for chunk in model.astream(second_messages):
        text = chunk.text
        if text:
            final_parts.append(text)
            yield ChatEvent("token", {"content": text})

    final_text = "".join(final_parts)
    rows_to_write = [
        NewMessage("user", message),
        NewMessage("assistant", first_text, tool_calls=_stored_calls(calls)),
    ]
    rows_to_write.extend(
        NewMessage(
            "tool",
            outcome.as_tool_content(),
            tool_call_id=outcome.call_id,
        )
        for outcome in outcomes
    )
    rows_to_write.append(NewMessage("assistant", final_text))
    await asyncio.to_thread(
        append_messages, database, session_id, rows_to_write
    )
    yield ChatEvent("done", {})
