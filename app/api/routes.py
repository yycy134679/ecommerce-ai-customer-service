from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterable
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel

from ..config import Settings
from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..schemas import AftersalesOrder, AftersalesRequest, ChatRequest
from ..services.chat import stream_turn
from ..services.extraction import (
    ExtractionFormatError,
    ExtractionUpstreamError,
    extract_aftersales,
)
from ..tools.registry import ToolRegistry
from .deps import (
    get_database_dep,
    get_knowledge_dep,
    get_model_dep,
    get_settings_dep,
    get_tool_registry_dep,
)


logger = logging.getLogger(__name__)
router = APIRouter()


def sse(event: str, data: dict) -> ServerSentEvent:
    """保留中文原文，避免 curl 输出被转义成 Unicode 序列。"""

    return ServerSentEvent(event=event, raw_data=json.dumps(data, ensure_ascii=False))


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    body: ChatRequest,
    settings: Settings = Depends(get_settings_dep),
    model: BaseChatModel = Depends(get_model_dep),
    database: Database = Depends(get_database_dep),
    registry: ToolRegistry = Depends(get_tool_registry_dep),
    knowledge: KnowledgeBase = Depends(get_knowledge_dep),
) -> AsyncIterable[ServerSentEvent]:
    session_id = body.session_id or uuid4().hex
    try:
        async for event in stream_turn(
            model,
            settings,
            database,
            registry,
            session_id,
            body.message,
            knowledge=knowledge,
        ):
            yield sse(event.name, event.data)
    except Exception as exc:  # 上游或数据库错误统一转成可重试的流事件
        logger.warning("chat stream failed: %s", type(exc).__name__)
        yield sse("error", {"message": "模型服务暂时不可用，请稍后重试"})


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
