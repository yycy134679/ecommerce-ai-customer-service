"""查询计划、生成与裁判共用模型调用名额。"""
from __future__ import annotations

import asyncio
import re
from urllib.parse import urlsplit

import httpx
import openai
from pydantic import SecretStr


class EvaluationStopped(Exception):
    """等待名额时用户已停止评估，不计为调用失败。"""


def exception_details(exc, settings):
    secrets = []
    fields = getattr(type(settings), "model_fields", {})
    for name in fields:
        value = getattr(settings, name)
        if isinstance(value, SecretStr):
            secrets.append(value.get_secret_value())
        if name.endswith("_url") or name.endswith("_uri"):
            parsed = urlsplit(str(value))
            secrets.extend(part for part in (parsed.username, parsed.password) if part)
    details = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc)
        for secret in sorted((s for s in secrets if s), key=len, reverse=True):
            text = text.replace(secret, "[已隐藏]")
        text = re.sub(r'''(?i)(["']?authorization["']?\s*[:=]\s*["']?(?:bearer\s+)?)[^\s,}\]"']+''', r"\1[已隐藏]", text)
        details.append(f"{type(exc).__name__}: {text}" if text else type(exc).__name__)
        exc = exc.__cause__ if exc.__cause__ is not None else (None if exc.__suppress_context__ else exc.__context__)
    return " <- ".join(details)


def transient_error(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError, openai.APIConnectionError)):
            return True
        if isinstance(exc, (httpx.HTTPStatusError, openai.APIStatusError)):
            return exc.response.status_code in {408, 409, 429} or exc.response.status_code >= 500
        if type(exc) is RuntimeError:
            return True
        exc = exc.__cause__ if exc.__cause__ is not None else (None if exc.__suppress_context__ else exc.__context__)
    return False


async def retry_step(operation, cancelled, *, retryable=transient_error):
    for attempt in range(2):
        if cancelled():
            raise EvaluationStopped()
        try:
            return await operation()
        except Exception as exc:
            if attempt or not retryable(exc):
                raise
        # 退避期间释放模型名额，停止请求生效后不再发起下一次调用。
        await asyncio.sleep(2)


async def model_step(engine, operation, cancelled, *, retryable=transient_error):
    slots = getattr(engine, "_eval_model_slots", None)
    if slots is None:
        slots = engine._eval_model_slots = asyncio.Semaphore(getattr(engine.settings, "rag_eval_concurrency", 10))

    async def once():
        async with slots:
            if cancelled():
                raise EvaluationStopped()
            # 等待名额不占上游超时预算；实际调用开始后才计时。
            return await asyncio.wait_for(operation(), 120)

    return await retry_step(once, cancelled, retryable=retryable)


def progress_message(run):
    message = f"检索 {run.get('retrieved', 0)}/{run['total']}"
    if run.get("mode") == "end_to_end":
        message += f"；生成评估 {run.get('generation_completed', 0)}/{run['generation_total']}"
    return message + f"；失败 {run.get('failed', 0)}"
