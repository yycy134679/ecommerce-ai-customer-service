import pytest

from app.config import load_settings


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
