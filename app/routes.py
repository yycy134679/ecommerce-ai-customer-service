from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterable
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from .config import Settings
from .prompts import extraction_prompt
from .schemas import AftersalesOrder, AftersalesRequest, ChatRequest
from .services import stream_reply
from .sessions import SessionStore


logger = logging.getLogger(__name__)
router = APIRouter()


def sse(event: str, data: dict) -> ServerSentEvent:
    """保留中文原文，避免 curl 输出被转义成 Unicode 序列。"""

    return ServerSentEvent(event=event, raw_data=json.dumps(data, ensure_ascii=False))


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_model_dep(request: Request) -> BaseChatModel:
    return request.app.state.chat_model


def get_sessions_dep(request: Request) -> SessionStore:
    return request.app.state.sessions


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    body: ChatRequest,
    settings: Settings = Depends(get_settings_dep),
    model: BaseChatModel = Depends(get_model_dep),
    sessions: SessionStore = Depends(get_sessions_dep),
) -> AsyncIterable[ServerSentEvent]:
    session_id = body.session_id or uuid4().hex
    yield sse("session", {"session_id": session_id})

    parts: list[str] = []
    try:
        async for text in stream_reply(
            model, settings, sessions.history(session_id), body.message
        ):
            parts.append(text)
            yield sse("token", {"content": text})
    except Exception as exc:  # 上游错误统一转成可重试的流事件
        logger.warning("chat stream failed: %s", type(exc).__name__)
        yield sse("error", {"message": "模型服务暂时不可用，请稍后重试"})
        return

    sessions.append_turn(session_id, body.message, "".join(parts))
    yield sse("done", {})


@router.post("/aftersales/extract", response_model=AftersalesOrder)
async def extract_aftersales(
    body: AftersalesRequest,
    settings: Settings = Depends(get_settings_dep),
    model: BaseChatModel = Depends(get_model_dep),
) -> AftersalesOrder:
    structured = model.with_structured_output(
        AftersalesOrder, method=settings.structured_output_method
    )
    try:
        result = await (extraction_prompt | structured).ainvoke({"text": body.text})
    except (ValidationError, OutputParserException) as exc:
        logger.warning("extraction output invalid: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502, detail="模型返回的售后信息不符合约定格式"
        ) from None
    except Exception as exc:
        logger.warning("extraction upstream failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502, detail="模型服务暂时不可用，请稍后重试"
        ) from None

    if isinstance(result, AftersalesOrder):
        return result
    try:
        return AftersalesOrder.model_validate(result)
    except ValidationError:
        raise HTTPException(
            status_code=502, detail="模型返回的售后信息不符合约定格式"
        ) from None
