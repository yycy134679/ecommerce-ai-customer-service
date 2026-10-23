from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from ..db.database import Database
from ..knowledge.errors import KnowledgeUnavailable
from .registry import ToolRegistry, ToolSpec


logger = logging.getLogger(__name__)
MAX_TOOL_CALLS_PER_TURN = 3


@dataclass(frozen=True)
class ToolContext:
    database: Database
    conversation_id: str
    knowledge: Any = None


@dataclass
class ToolOutcome:
    call_id: str
    name: str
    ok: bool
    attempts: int
    data: Any = None
    error: str | None = None

    def as_tool_content(self) -> str:
        import json

        payload = (
            {"ok": True, "data": self.data}
            if self.ok
            else {"ok": False, "error": self.error or "执行失败"}
        )
        return json.dumps(payload, ensure_ascii=False)


def _payload(spec: ToolSpec, args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    schema = spec.tool.args_schema
    if schema is not None:
        validated = schema.model_validate(args)
        values = validated.model_dump()
    else:
        values = dict(args)
    if "database" in spec.requires:
        values["database"] = context.database
    if "conversation_id" in spec.requires:
        values["conversation_id"] = context.conversation_id
    if "knowledge" in spec.requires:
        values["knowledge"] = context.knowledge
    return values


def _validation_error(exc: ValidationError) -> str:
    details = []
    for item in exc.errors():
        field = ".".join(str(part) for part in item["loc"])
        details.append(f"{field}: {item['msg']}")
    return "参数不合法：" + "；".join(details)


async def execute_tool(
    registry: ToolRegistry,
    call: dict[str, Any],
    context: ToolContext,
    timeout: float,
    max_retries: int,
) -> ToolOutcome:
    started = time.monotonic()
    call_id = str(call.get("id") or "")
    name = str(call.get("name") or "")
    args = call.get("args") or {}

    def finish(outcome: ToolOutcome) -> ToolOutcome:
        logger.info(
            "tool=%s ok=%s attempts=%d elapsed_ms=%d",
            outcome.name or "unknown",
            outcome.ok,
            outcome.attempts,
            int((time.monotonic() - started) * 1000),
        )
        return outcome

    spec = registry.get(name)
    if spec is None:
        return finish(ToolOutcome(call_id, name, False, 0, error="没有这个工具"))
    if not isinstance(args, dict):
        return finish(
            ToolOutcome(call_id, name, False, 0, error="参数不合法：参数必须是对象")
        )
    try:
        payload = _payload(spec, args, context)
    except ValidationError as exc:
        return finish(
            ToolOutcome(call_id, name, False, 0, error=_validation_error(exc))
        )

    attempts = 0
    while True:
        attempts += 1
        try:
            data = await asyncio.wait_for(
                asyncio.to_thread(spec.tool.invoke, payload), timeout=timeout
            )
            return finish(ToolOutcome(call_id, name, True, attempts, data=data))
        except TimeoutError:
            transient_error = "查询超时"
        except KnowledgeUnavailable:
            transient_error = "系统暂时不可用"
        except OperationalError:
            transient_error = "系统暂时不可用"
        except Exception:
            return finish(
                ToolOutcome(call_id, name, False, attempts, error="执行失败")
            )

        if not spec.retryable or attempts > max_retries:
            return finish(
                ToolOutcome(call_id, name, False, attempts, error=transient_error)
            )
        await asyncio.sleep(min(0.05 * attempts, 0.2))


async def execute_calls(
    registry: ToolRegistry,
    calls: list[dict[str, Any]],
    context: ToolContext,
    timeout: float,
    max_retries: int,
    knowledge_timeout: float | None = None,
) -> AsyncIterator[ToolOutcome]:
    """按完成顺序产出结果，让页面能立刻更新每个工具的状态。"""

    runnable = calls[:MAX_TOOL_CALLS_PER_TURN]
    tasks = [
        asyncio.create_task(
            execute_tool(registry, call, context,
                         knowledge_timeout if call.get("name") == "query_faq" and knowledge_timeout is not None else timeout,
                         max_retries)
        )
        for call in runnable
    ]
    try:
        for completed in asyncio.as_completed(tasks):
            yield await completed
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
    for call in calls[MAX_TOOL_CALLS_PER_TURN:]:
        yield ToolOutcome(
            str(call.get("id") or ""),
            str(call.get("name") or ""),
            False,
            0,
            error="本轮最多调用 3 个工具，未执行",
        )
