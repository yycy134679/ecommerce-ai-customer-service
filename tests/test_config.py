from pathlib import Path

import pytest

from app.config import Settings, load_settings


def test_missing_required_settings_names_every_variable(monkeypatch):
    for name in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "DATABASE_URL",
        "EMBEDDING_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError) as exc:
        load_settings(env_file=None)
    message = str(exc.value)
    assert "LLM_BASE_URL" in message
    assert "LLM_API_KEY" in message
    assert "LLM_MODEL" in message
    assert "DATABASE_URL" in message
    assert "EMBEDDING_API_KEY" in message


def test_empty_required_settings_are_reported(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("EMBEDDING_API_KEY", "")
    with pytest.raises(RuntimeError) as exc:
        load_settings(env_file=None)
    message = str(exc.value)
    assert "LLM_BASE_URL" in message
    assert "LLM_API_KEY" in message
    assert "LLM_MODEL" in message
    assert "DATABASE_URL" in message
    assert "EMBEDDING_API_KEY" in message


def test_checkpoint_path_defaults_to_local_data_directory():
    settings = Settings(
        _env_file=None,
        llm_base_url="http://upstream.test/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        embedding_api_key="test-embedding-key",
        database_url="sqlite+pysqlite:///:memory:",
    )
    assert settings.checkpoint_path == Path("data/langgraph-checkpoints.sqlite")
    assert settings.agent_max_steps == 6
