from app.config import Settings
from app.model import build_chat_model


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


def test_intent_model_reuses_chat_or_selects_configured_name():
    from app.model import build_intent_model
    sentinel = object()
    assert build_intent_model(_settings(), sentinel) is sentinel
    model = build_intent_model(_settings(intent_model='intent-large'), sentinel)
    assert model.model_name == 'intent-large'
    assert model.stream_usage


def test_intent_cost_mode_is_rejected_and_seed_defaults_are_inert():
    import pytest
    from pydantic import ValidationError
    settings = _settings()
    assert settings.intent_mode == 'accuracy' and settings.intent_conf_threshold == .8
    assert settings.intent_small_model == ''
    with pytest.raises(ValidationError):
        _settings(intent_mode='cost')
