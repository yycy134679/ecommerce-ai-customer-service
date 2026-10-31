import asyncio

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from app.knowledge.errors import KnowledgeUnavailable
from app.rag_eval.execution import EvaluationStopped, exception_details, retry_step, transient_error


class Settings(BaseModel):
    api_key: SecretStr = SecretStr("example-secret")
    database_url: str = "mysql://user:database-password@localhost/db"


def test_error_details_preserve_exception_chain_and_hide_credentials():
    try:
        int("example-secret")
    except ValueError as cause:
        error = KnowledgeUnavailable("查询失败，密码 database-password")
        error.__cause__ = cause

    detail = exception_details(error, Settings())
    assert "KnowledgeUnavailable: 查询失败" in detail
    assert "ValueError: invalid literal" in detail
    assert "example-secret" not in detail
    assert "database-password" not in detail
    assert detail.count("[已隐藏]") == 2
    assert not transient_error(error)


def test_authorization_header_is_hidden():
    error = ValueError("{'Authorization': 'Bearer another-secret'}")
    detail = exception_details(error, Settings())
    assert "another-secret" not in detail
    assert "[已隐藏]" in detail


def test_real_connection_failure_is_retried_and_preserves_final_error():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        async with httpx.AsyncClient(trust_env=False, timeout=1) as client:
            return await client.get("http://127.0.0.1:1/")

    async def run():
        with pytest.raises(httpx.ConnectError):
            await retry_step(operation, lambda: False)

    asyncio.run(run())
    assert attempts == 2


def test_stop_during_retry_delay_does_not_start_another_attempt():
    attempts = 0
    stopped = False

    async def operation():
        nonlocal attempts, stopped
        attempts += 1
        stopped = True
        async with httpx.AsyncClient(trust_env=False, timeout=1) as client:
            return await client.get("http://127.0.0.1:1/")

    async def run():
        with pytest.raises(EvaluationStopped):
            await retry_step(operation, lambda: stopped)

    asyncio.run(run())
    assert attempts == 1


def test_deterministic_error_is_not_retried():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        return int("invalid")

    async def run():
        with pytest.raises(ValueError, match="invalid literal"):
            await retry_step(operation, lambda: False)

    asyncio.run(run())
    assert attempts == 1
