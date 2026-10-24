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
from ..knowledge.answering import (
    EvidenceAnswer, REFUSAL, record_low_confidence, citation_sources, answer_from_evidence, final_answer,
)
from ..prompts import chat_prompt
from ..repositories.conversations import ensure_conversation
from ..repositories.messages import (
    NewMessage,
    StoredMessage,
    append_messages,
    list_messages,
)
from ..tools.executor import ToolContext, execute_calls
from ..tools.actions import AGENT_CONTROL_TOOL_NAMES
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


def _is_clarifying_question(text: str) -> bool:
    """缺少订单号、型号等信息时，允许模型先追问，不把追问当成知识回答。"""

    value = text.strip()
    if not value or len(value) > 160:
        return False
    # 追问只能索取信息，不能夹带天数、金额、政策等未核实事实。
    factual = ("到账", "退款", "退货", "换货", "运费", "包邮", "天", "小时", "元",
               "保修", "发票", "承诺", "保证", "库存", "发货", "物流", "签收",
               "地址", "政策", "工作日")
    if any(marker in value for marker in factual) or any(char.isdigit() for char in value):
        return False
    requests = ("请提供", "请告诉", "方便告诉", "请补充")
    asks = ("请问", "哪款", "哪个订单", "什么型号")
    return any(marker in value for marker in requests) or (
        any(mark in value for mark in "？?") and any(marker in value for marker in asks)
    )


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
    turn_trace: dict | None = None,
) -> AsyncIterator[ChatEvent]:
    """一轮对话：模型选工具，执行，回灌，最终回答流式产出。"""

    trace = turn_trace if turn_trace is not None else {}
    trace.update(sources=[], decision="answered", reason="")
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

    guard = getattr(knowledge, "guard", None)
    # T6 切换生产入口前，旧聊天链路继续使用原来的工具集合和工具协议。
    first_bound = model.bind_tools(
        [tool for tool in registry.tools if tool.name not in AGENT_CONTROL_TOOL_NAMES]
    )
    first_text_parts: list[str] = []
    accumulated: Any = None
    async for chunk in first_bound.astream(messages):
        text = chunk.text
        if text:
            first_text_parts.append(text)
            if guard is None:
                yield ChatEvent("token", {"content": text})
        accumulated = chunk if accumulated is None else accumulated + chunk

    first_text = "".join(first_text_parts)
    calls = _tool_calls(accumulated)
    if guard is not None:
        for call in calls:
            if call["name"] == "query_faq":
                call["args"]["keyword"] = message

    if not calls:
        if guard is not None:
            # 寒暄无需知识；其余无工具回答不能绕过证据检查。
            if message.strip(" ！!。~～") in {"你好", "您好", "谢谢", "再见", "嗨"}:
                first_text = "你好，我可以帮你查询订单、物流和售后问题。"
            elif _is_clarifying_question(first_text):
                trace["decision"] = "clarification"
                first_text = "请提供订单号或商品型号，我才能继续判断。"
            else:
                first_text = REFUSAL
                trace.update(decision="refused", reason="本轮没有查询到工具或知识证据")
                await asyncio.to_thread(record_low_confidence, database, message, session_id,
                                        "chat_no_evidence", "本轮没有查询到工具或知识证据")
            yield ChatEvent("token", {"content": first_text})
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
        knowledge_timeout=settings.retrieval_timeout_seconds if guard else None,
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
    trace["tools"] = [{"name": o.name, "ok": o.ok, "error": o.error} for o in outcomes]
    if any(not o.ok for o in outcomes):
        trace["error"] = "工具调用失败：" + "；".join(str(o.error) for o in outcomes if not o.ok)

    context_message = SystemMessage(
        content=_tool_context(calls, outcomes, registry)
    )
    second_messages = messages[:-1] + [context_message] + [messages[-1]]
    # 第二次不交出工具：部分 OpenAI 兼容上游不识别 tool_choice="none"，
    # 会把工具调用写成正文标记。不绑定工具才能保证只收敛一次。
    if guard is not None:
        faq_outcomes = [o for o in outcomes if o.name == "query_faq"]
        sources = citation_sources([item for outcome in faq_outcomes
                                    for item in (outcome.data if outcome.ok and isinstance(outcome.data, list) else [])])
        trace["sources"] = sources
        business = [(c, o) for c, o in zip(calls, outcomes) if o.name != "query_faq" and o.ok]
        business_context = _tool_context([c for c, _ in business], [o for _, o in business], registry) if business else ""
        entry_point = "chat_generation"
        if faq_outcomes and not sources:
            entry_point = "chat_retrieval"
            failures = [o.error for o in faq_outcomes if not o.ok]
            reason = "知识检索失败：" + str(failures[0]) if failures else "未召回达到置信度下限的知识块"
            result = EvidenceAnswer(sufficient=False, reason=reason, answer="")
        elif not sources and not business:
            result = EvidenceAnswer(sufficient=False, reason="本轮工具没有返回有效证据", answer="")
        else:
            try:
                result = await answer_from_evidence(guard, message, sources, business_context)
            except Exception:
                trace["error"] = "生成阶段证据充分性检查失败"
                result = EvidenceAnswer(sufficient=False, reason="生成阶段证据充分性检查失败", answer="")
        trace.update(decision="answered" if result.sufficient else "refused", reason=result.reason)
        if not result.sufficient:
            await asyncio.to_thread(record_low_confidence, database, message, session_id,
                                    entry_point, result.reason)
            final_text = REFUSAL
        else:
            final_text = final_answer(result)
            if sources:
                yield ChatEvent("sources", {"sources": sources})
        tickets = [o.data["ticket_no"] for o in outcomes
                   if o.name == "create_ticket" and o.ok and isinstance(o.data, dict) and o.data.get("ticket_no")]
        for ticket in tickets:
            if ticket not in final_text:
                if not result.sufficient:
                    final_text = "知识库没有足够依据回答这个问题，我无法确认。"
                final_text += f"\n已创建人工工单：{ticket}，等待人工客服跟进。"
        yield ChatEvent("token", {"content": final_text})
    else:
        final_parts: list[str] = []
        async for chunk in model.astream(second_messages):
            text = chunk.text
            if text:
                final_parts.append(text)
                yield ChatEvent("token", {"content": text})
        final_text = "".join(final_parts)
    rows_to_write = [
        NewMessage("user", message),
        NewMessage("assistant", "" if guard else first_text, tool_calls=_stored_calls(calls)),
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
