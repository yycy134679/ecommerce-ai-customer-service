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
