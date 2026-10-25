from app.config import Settings
import pytest

from app.services.context import budget_for
from app.model import (
    build_chat_model,
    build_summary_model,
    resolve_model_context_window,
)


def _settings(**overrides):
    values = {
        "llm_base_url": "http://upstream.test/v1",
        "llm_api_key": "test-key",
        "llm_model": "test-model",
        "embedding_api_key": "test-embedding-key",
        "database_url": "sqlite+pysqlite:///:memory:",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_reasoning_effort_defaults_to_medium(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    assert _settings().llm_reasoning_effort == "medium"


def test_reasoning_effort_is_passed_to_chat_model():
    model = build_chat_model(_settings(llm_reasoning_effort="high"))
    assert model.reasoning_effort == "high"


def test_chat_model_requests_streaming_usage():
    model = build_chat_model(_settings())
    assert model.stream_usage is True
    assert model.max_tokens == 10000


def test_intent_model_reuses_chat_or_selects_configured_name():
    from app.model import build_intent_model
    sentinel = object()
    assert build_intent_model(_settings(), sentinel) is sentinel
    model = build_intent_model(_settings(intent_model='intent-large'), sentinel)
    assert model.model_name == 'intent-large'
    assert model.stream_usage


def test_intent_cost_mode_is_rejected_and_seed_defaults_are_inert():
    from pydantic import ValidationError
    settings = _settings()
    assert settings.intent_mode == 'accuracy' and settings.intent_conf_threshold == .8
    assert settings.intent_small_model == ''
    with pytest.raises(ValidationError):
        _settings(intent_mode='cost')


def test_context_window_is_explicit_or_resolved_from_builtin_model_table():
    assert resolve_model_context_window(
        _settings(model_context_window=18000)
    ) == 18000
    assert resolve_model_context_window(
        _settings(llm_model="gpt-4o-mini-2024-07-18")
    ) == 128000
    with pytest.raises(ValueError, match="MODEL_CONTEXT_WINDOW"):
        resolve_model_context_window(_settings())
    with pytest.raises(ValueError, match="MODEL_CONTEXT_WINDOW"):
        budget_for(_settings())


def test_summary_model_reuses_each_llm_setting_when_blank():
    model = build_summary_model(_settings(llm_model="gpt-4o-mini"))

    assert model.model_name == "gpt-4o-mini"
    assert model.openai_api_base == "http://upstream.test/v1"
    assert model.openai_api_key.get_secret_value() == "test-key"
    assert model.max_tokens == 10000
    assert model.stream_usage is True


def test_summary_model_uses_its_own_configured_values():
    model = build_summary_model(
        _settings(
            summary_model="summary-model",
            summary_base_url="http://summary.test/v1",
            summary_api_key="summary-key",
        )
    )

    assert model.model_name == "summary-model"
    assert model.openai_api_base == "http://summary.test/v1"
    assert model.openai_api_key.get_secret_value() == "summary-key"


def test_summary_model_disables_sdk_retries_without_changing_chat_model():
    settings = _settings(llm_model="gpt-4o-mini")

    summary = build_summary_model(settings)
    chat = build_chat_model(settings)

    assert summary.max_retries == 0
    assert chat.max_retries is None
