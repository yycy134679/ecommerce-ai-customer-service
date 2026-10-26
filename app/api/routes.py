from __future__ import annotations

import json
from collections.abc import AsyncIterable
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel

from ..agent.runtime import AgentRuntime, NoPendingOrderSelection
from ..config import Settings
from ..db.database import Database
from ..repositories.conversations import list_user_conversations, read_context
from ..repositories.messages import list_messages
from ..repositories.tickets import create_ticket
from ..schemas import (
    AftersalesOrder, AftersalesRequest, ChatRequest, CreateTicketRequest,
    CreateRefundRequest, RequestType, ResumeRequest,
)
from ..services.context import UserInputTooLong, validate_user_input
from ..services.extraction import (
    ExtractionFormatError,
    ExtractionUpstreamError,
    extract_aftersales,
)
from .deps import (
    get_agent_runtime_dep,
    get_database_dep,
    get_model_dep,
    get_settings_dep,
)


router = APIRouter()


def validate_chat_input(
    body: ChatRequest, settings: Settings = Depends(get_settings_dep)
) -> ChatRequest:
    """在 SSE 响应头发出前拒绝超长输入。"""

    try:
        validate_user_input(settings, body.message)
    except UserInputTooLong as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return body


def sse(event: str, data: dict) -> ServerSentEvent:
    """保留中文原文，避免 curl 输出被转义成 Unicode 序列。"""

    return ServerSentEvent(event=event, raw_data=json.dumps(data, ensure_ascii=False))


@router.get("/api/conversations")
def conversations(
    user_id: str = "guest", database: Database = Depends(get_database_dep)
) -> list[dict[str, object]]:
    """返回用户最近 50 个会话，供聊天侧栏读取。"""

    return list_user_conversations(database, user_id)


@router.get("/api/conversations/{conversation_id}/messages")
def conversation_messages(
    conversation_id: str, database: Database = Depends(get_database_dep), include_ids: bool = False
) -> list[dict]:
    """返回会话的 user/assistant 正文，不暴露工具调用。"""

    try:
        read_context(database, conversation_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="会话不存在") from None
    return [
        {"role": message.role, "content": message.content, **({"id": message.id} if include_ids else {})}
        for message in list_messages(database, conversation_id)
        if message.role in {"user", "assistant"}
        and message.content.strip()
    ]


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    body: ChatRequest = Depends(validate_chat_input),
    runtime: AgentRuntime = Depends(get_agent_runtime_dep),
) -> AsyncIterable[ServerSentEvent]:
    session_id = body.session_id or uuid4().hex
    async for event in runtime.stream_turn(session_id, body.message):
        yield sse(event.name, event.data)


@router.post("/api/actions/create-ticket")
def create_action_ticket(
    body: CreateTicketRequest,
    database: Database = Depends(get_database_dep),
) -> dict[str, str]:
    """顾客确认表单后只写一张工单，不转人工，也不改会话状态。"""

    try:
        ticket = create_ticket(
            database,
            conversation_id=body.session_id,
            description=body.description,
            ticket_type=body.ticket_type.value,
        )
    except ValueError:
        raise HTTPException(status_code=404, detail="会话不存在") from None
    return {"ticket_no": ticket["ticket_no"]}


async def _resume_events(
    body: ResumeRequest,
    runtime: AgentRuntime = Depends(get_agent_runtime_dep),
):
    """响应头前取得首事件，锁由运行时持有到依赖退出。"""
    events = runtime.resume_turn(body.session_id, body.order_id, confirmed=body.confirmed, confirmation_id=body.confirmation_id)
    try:
        try:
            first = await anext(events)
        except NoPendingOrderSelection as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        yield first, events
    finally:
        await events.aclose()


@router.post("/api/actions/resume", response_class=EventSourceResponse)
async def resume_action(events=Depends(_resume_events)) -> AsyncIterable[ServerSentEvent]:
    first, remaining = events
    yield sse(first.name, first.data)
    async for event in remaining:
        yield sse(event.name, event.data)


@router.post("/api/actions/create-refund")
def create_refund(
    body: CreateRefundRequest,
    database: Database = Depends(get_database_dep),
) -> dict[str, str]:
    description = f"退款原因：{body.reason.value}"
    if body.description and body.description.strip():
        description += f"\n补充说明：{body.description.strip()}"
    try:
        ticket = create_ticket(
            database, conversation_id=body.session_id, description=description,
            ticket_type=RequestType.RETURN_REFUND.value, order_id=body.order_id,
        )
    except ValueError:
        raise HTTPException(status_code=404, detail="会话不存在") from None
    return {"ticket_no": ticket["ticket_no"]}


@router.post("/aftersales/extract", response_model=AftersalesOrder)
async def extract(
    body: AftersalesRequest,
    settings: Settings = Depends(get_settings_dep),
    model: BaseChatModel = Depends(get_model_dep),
) -> AftersalesOrder:
    try:
        return await extract_aftersales(model, settings, body.text)
    except ExtractionFormatError:
        raise HTTPException(
            status_code=502, detail="模型返回的售后信息不符合约定格式"
        ) from None
    except ExtractionUpstreamError:
        raise HTTPException(
            status_code=502, detail="模型服务暂时不可用，请稍后重试"
        ) from None


@router.get("/knowledge/chunks/{chunk_id}")
def source_chunk(chunk_id: int, database: Database = Depends(get_database_dep)):
    from ..repositories.knowledge import get_chunk
    row = get_chunk(database, chunk_id)
    if row is None:
        raise HTTPException(status_code=404, detail="来源知识块已更新或不存在")
    return {"id": row.id, "question": row.questions, "answer": row.answer,
            "section_path": row.section_path, "category": row.category}


@router.get("/knowledge/chunks/{chunk_id}/view", include_in_schema=False)
def source_chunk_view(chunk_id: int, database: Database = Depends(get_database_dep)):
    from html import escape
    from fastapi.responses import HTMLResponse
    source = source_chunk(chunk_id, database)
    path = escape(source["section_path"] or source["category"])
    answer = escape(source["answer"])
    return HTMLResponse(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>来源知识块</title>
<style>body{{max-width:760px;margin:48px auto;padding:0 24px;color:#17251f;font:17px/1.8 sans-serif}}pre{{white-space:pre-wrap;font:inherit}}a{{color:#1f5a48}}</style>
<a href="/">返回客服</a><h1>来源知识块 #{chunk_id}</h1><p>{path}</p><pre>{answer}</pre></html>""")
