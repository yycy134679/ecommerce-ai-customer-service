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


def test_context_budget_defaults_and_agent_step_aliases(monkeypatch):
    required = {
        "LLM_BASE_URL": "http://upstream.test/v1",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "gpt-4o-mini",
        "DATABASE_URL": "sqlite+pysqlite:///:memory:",
        "EMBEDDING_API_KEY": "test-embedding-key",
    }
    for name, value in required.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    monkeypatch.setenv("AGENT_MAX_STEPS", "5")
    monkeypatch.setenv("HISTORY_MAX_TOKENS", "17")

    settings = load_settings(env_file=None)

    assert settings.agent_max_steps == 3
    assert settings.max_agent_steps == 3
    assert settings.context_budget_turns == 20
    assert settings.max_user_input_tokens == 2000
    assert settings.max_output_tokens == 10000
    assert settings.system_prompt_tokens == 700
    assert settings.evidence_tokens_per_chunk == 160
    assert settings.rerank_top_k == 10
    assert settings.layer1_ratio == 0.7
    assert settings.layer2_reply_keep_chars == 60
    assert settings.layer2_tool_keep_tokens == 200
    assert settings.tool_result_max_tokens == 3000
    assert settings.agent_step_ai_tokens == 500
    assert settings.summary_inject_segments == 3
    assert settings.summary_tokens_per_segment == 250
    assert settings.budget_safety_margin == 1000
    assert settings.zh_chars_per_token == 1.2
    assert settings.context_window_max_tokens == 0
    assert settings.model_context_window == 0
    assert settings.history_max_tokens == 17
