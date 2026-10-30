from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
from jsonschema import ValidationError
from jsonschema.validators import validator_for
from langchain_core.messages import ToolMessage
from sqlalchemy.exc import OperationalError

from ..db.database import Database
from ..knowledge.errors import KnowledgeUnavailable
from ..repositories.tool_audits import insert_tool_audit
from .registry import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)
MAX_TOOL_CALLS_PER_TURN = 3


@dataclass(frozen=True)
class ToolContext:
    database: Database
    conversation_id: str | None
    knowledge: Any = None
    confirmed_call_id: str | None = None
    ticket_requested: bool = False
    origins: dict[str, dict[str, Any]] = field(default_factory=dict)
    denied_calls: dict[str, str] = field(default_factory=dict)
    demo_ticket_delay_seconds: float = 0
    customer_id: str | None = None
    order_id: str | None = None


@dataclass
class ToolOutcome:
    call_id: str
    name: str
    ok: bool
    attempts: int
    data: Any = None
    error: str | None = None
    status: str = "成功"
    error_kind: str | None = None

    def as_tool_content(self) -> str:
        payload = ({"ok": True, "data": self.data} if self.ok else
                   {"ok": False, "error": self.error or "执行失败", "error_kind": self.error_kind})
        return json.dumps(payload, ensure_ascii=False)


def validation_error(spec: ToolSpec, args: Any) -> str | None:
    """预览前仅校验，不执行、不写审计；实际拒绝统一交给引擎。"""
    try:
        validator_for(spec.json_schema)(spec.json_schema).validate(args)
    except ValidationError as exc:
        path = ".".join(map(str, exc.absolute_path)) or "参数"
        return f"参数不合法：{path}: {exc.message}；请修正参数或向顾客追问"
    return None


def _payload(spec: ToolSpec, args: dict, context: ToolContext) -> dict:
    values = dict(args)
    for name in spec.requires:
        values[name] = getattr(context, name)
    return values


def _transient(exc: Exception) -> bool:
    if isinstance(exc, BaseExceptionGroup):
        return all(_transient(item) for item in exc.exceptions)
    return isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError, KnowledgeUnavailable)) or (isinstance(exc, OperationalError) and exc.connection_invalidated)


def _timed_out(exc: Exception) -> bool:
    if isinstance(exc, BaseExceptionGroup):
        return any(_timed_out(item) for item in exc.exceptions)
    return isinstance(exc, (TimeoutError, httpx.TimeoutException))


def _mcp_data(message: Any) -> Any:
    if not isinstance(message, ToolMessage):
        return message
    if message.status == "error":
        raise RuntimeError("MCP 工具返回错误")
    artifact = message.artifact
    data = artifact.get("structured_content") if isinstance(artifact, dict) else getattr(artifact, "structured_content", None)
    if data is not None:
        return data
    content = message.content
    if isinstance(content, list):
        texts = [block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"]
        content = "\n".join(texts)
    try:
        return json.loads(content)
    except (ValueError, TypeError):
        return content


async def execute_tool(registry: ToolRegistry, call: dict[str, Any], context: ToolContext,
                       timeout: float, max_retries: int) -> ToolOutcome:
    started = time.monotonic()
    call_id, name = str(call.get("id") or ""), str(call.get("name") or "")
    args = call.get("args", {})
    spec = registry.get(name)
    origin = context.origins.get(name, {})

    async def finish(outcome):
        elapsed = min(int((time.monotonic() - started) * 1000), 4294967295)
        try:
            await asyncio.to_thread(
                insert_tool_audit, context.database,
                conversation_id=context.conversation_id, tool_call_id=call_id[:64] or None,
                tool_name=name[:128] or "unknown", tool_source=spec.source if spec else origin.get("source", "builtin"),
                mcp_server=spec.mcp_server if spec else origin.get("mcp_server"), arguments=args,
                result_summary=outcome.as_tool_content()[:500], status=outcome.status,
                error_message=outcome.error[:512] if outcome.error else None,
                retry_count=max(0, outcome.attempts - 1), duration_ms=elapsed,
            )
        except Exception:
            logger.warning("工具审计写入失败 tool=%s call_id=%s", name, call_id, exc_info=False)
        logger.info("tool=%s status=%s attempts=%d elapsed_ms=%d", name, outcome.status, outcome.attempts, elapsed)
        return outcome

    def failure(message, status="失败", attempts=0, kind="fault"):
        return ToolOutcome(call_id, name, False, attempts, error=message, status=status, error_kind=kind)

    if spec is None:
        return await finish(failure("工具当前不可用，请稍后重试" if origin else "没有这个工具"))
    if spec.customer_order_guard and context.customer_id is not None:
        from .business import owns_demo_order
        order_id = args.get("order_id") if isinstance(args, dict) else None
        if (not isinstance(order_id, str) or not re.fullmatch(r"[A-Za-z0-9]{1,32}", order_id)
                or not owns_demo_order(context.customer_id, order_id)):
            return await finish(failure("没有找到您的这笔订单", "权限拒绝", kind="order_not_owned"))
    invalid = validation_error(spec, args)
    if invalid:
        return await finish(failure(invalid, "校验拦下", kind="invalid_arguments"))
    denied = context.denied_calls.get(call_id)
    if spec.permission == "deny":
        denied = "本地权限规则不允许调用此工具"
    if spec.permission == "write" or name == "create_ticket":
        if not (context.ticket_requested and context.confirmed_call_id == call_id):
            denied = denied or "建工单需要顾客明确要求并在前端确认，未执行"
    if denied:
        return await finish(failure(denied, "权限拒绝", kind="permission_denied"))
    payload = _payload(spec, args, context)
    attempts = 0

    async def invoke():
        if name == "create_ticket" and context.demo_ticket_delay_seconds:
            await asyncio.sleep(context.demo_ticket_delay_seconds)
        if spec.source == "mcp":
            result = await spec.tool.ainvoke({"type": "tool_call", "id": call_id or "tool", "name": name, "args": payload})
            return _mcp_data(result)
        return await spec.tool.ainvoke(payload)

    while True:
        attempts += 1
        try:
            data = await asyncio.wait_for(invoke(), timeout=spec.timeout or timeout)
        except asyncio.CancelledError:
            await finish(failure("调用已取消", attempts=attempts))
            raise
        except Exception as exc:
            timed_out = _timed_out(exc)
            if (_transient(exc) and spec.retryable and spec.permission == "read"
                    and name != "create_ticket" and attempts <= max_retries):
                await asyncio.sleep(min(.2 * 2 ** (attempts - 1), 2))
                continue
            error = ("写操作超时，执行结果尚未确定，请勿重复提交" if timed_out and spec.permission == "write"
                     else "查询超时" if timed_out else "系统暂时不可用：KnowledgeUnavailable" if isinstance(exc, KnowledgeUnavailable)
                     else f"工具暂时不可用：{type(exc).__name__}")
            return await finish(failure(error, "超时" if timed_out else "失败", attempts))
        try:
            if spec.format_result:
                data = spec.format_result(data)
            outcome = ToolOutcome(call_id, name, True, attempts, data=data)
            outcome.as_tool_content()
        except Exception as exc:
            return await finish(failure(f"结果格式化失败：{type(exc).__name__}", attempts=attempts))
        return await finish(outcome)


async def execute_calls(registry: ToolRegistry, calls: list[dict[str, Any]], context: ToolContext,
                        timeout: float, max_retries: int, knowledge_timeout: float | None = None) -> AsyncIterator[ToolOutcome]:
    """按完成顺序产出；超量请求同样经过引擎拒绝并审计。"""
    tasks = []
    from dataclasses import replace
    for index, call in enumerate(calls):
        current = context
        if index >= MAX_TOOL_CALLS_PER_TURN:
            current = replace(context, denied_calls={**context.denied_calls, call["id"]: "本轮最多调用 3 个工具，未执行"})
        tasks.append(asyncio.create_task(execute_tool(
            registry, call, current,
            knowledge_timeout if call.get("name") == "query_faq" and knowledge_timeout is not None else timeout,
            max_retries)))
    try:
        for completed in asyncio.as_completed(tasks):
            yield await completed
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
