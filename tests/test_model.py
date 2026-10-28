import json

import httpx
from openai import OpenAI
import pytest

from app.config import Settings
from app.services.context import budget_for
from app.model import (
    build_chat_model,
    build_coreference_model,
    build_intent_model,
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


def test_reasoning_can_be_disabled_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_REASONING_EFFORT=none\n", encoding="utf-8")
    settings = Settings(
        _env_file=env_file,
        llm_base_url="http://upstream.test/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        embedding_api_key="test-embedding-key",
        database_url="sqlite+pysqlite:///:memory:",
    )
    assert settings.llm_reasoning_effort == "none"


def _request_payload_for(model) -> dict:
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "你好"}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model.client = OpenAI(
            api_key="test-key", base_url="http://upstream.test/v1", http_client=client,
        ).chat.completions
        assert model.invoke("你好").content == "你好"

    assert len(requests) == 1
    return requests[0]


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high"])
@pytest.mark.parametrize("purpose", ["chat", "intent", "summary"])
@pytest.mark.parametrize(
    ("model_name", "disable_payload"),
    [
        ("deepseek-chat", {"thinking": {"type": "disabled"}}),
        ("qwen3.8-flash", {"enable_thinking": False}),
    ],
)
def test_thinking_options_in_outgoing_request(effort, purpose, model_name, disable_payload):
    settings = _settings(
        llm_reasoning_effort=effort,
        llm_model=model_name if purpose == "chat" else "deepseek-chat",
        intent_model=model_name if purpose == "intent" else "",
        summary_model=model_name if purpose == "summary" else "",
    )
    if purpose == "intent":
        model = build_intent_model(settings, object())
    elif purpose == "summary":
        model = build_summary_model(settings)
    else:
        model = build_chat_model(settings)
    payload = _request_payload_for(model)

    if effort == "none":
        for key, value in disable_payload.items():
            assert payload[key] == value
        assert "reasoning_effort" not in payload
        assert (set(payload) & {"thinking", "enable_thinking"}) == set(disable_payload)
    else:
        assert payload["reasoning_effort"] == effort
        assert "thinking" not in payload
        assert "enable_thinking" not in payload


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high"])
@pytest.mark.parametrize(
    ("model_name", "disable_payload"),
    [
        ("qwen3.8-flash", {"enable_thinking": False}),
        ("deepseek-chat", {"thinking": {"type": "disabled"}}),
    ],
)
def test_coreference_always_disables_thinking(effort, model_name, disable_payload):
    settings = _settings(llm_model=model_name, llm_reasoning_effort=effort)
    payload = _request_payload_for(build_coreference_model(settings))
    for key, value in disable_payload.items():
        assert payload[key] == value
    assert "reasoning_effort" not in payload
    assert (set(payload) & {"thinking", "enable_thinking"}) == set(disable_payload)
    assert settings.llm_reasoning_effort == effort
    chat_payload = _request_payload_for(build_chat_model(settings))
    if effort == "none":
        assert all(chat_payload[key] == value for key, value in disable_payload.items())
    else:
        assert chat_payload["reasoning_effort"] == effort


def test_thinking_switch_uses_each_models_own_name():
    settings = _settings(
        llm_reasoning_effort="none",
        llm_model="qwen3.8-flash",
        summary_model="deepseek-chat",
    )

    chat_payload = _request_payload_for(build_chat_model(settings))
    summary_payload = _request_payload_for(build_summary_model(settings))

    assert chat_payload["enable_thinking"] is False
    assert "thinking" not in chat_payload
    assert summary_payload["thinking"] == {"type": "disabled"}
    assert "enable_thinking" not in summary_payload


def test_chat_model_requests_streaming_usage():
    model = build_chat_model(_settings())
    assert model.stream_usage is True
    assert model.max_tokens == 10000


def test_app_factory_constructs_separate_coreference_model_and_preserves_injection():
    from app.factory import create_app
    from tests.fakes import FakeChatModel

    settings = _settings(llm_model="qwen3.8-flash", llm_reasoning_effort="high")
    app = create_app(settings)
    assert app.state.chat_model.reasoning_effort == "high"
    assert app.state.coreference_model.extra_body == {"enable_thinking": False}
    fake = FakeChatModel()
    injected = create_app(settings, chat_model=fake)
    assert injected.state.coreference_model is fake
    separate = FakeChatModel()
    injected = create_app(settings, chat_model=fake, coreference_model=separate)
    assert injected.state.coreference_model is separate


def test_intent_model_reuses_chat_or_selects_configured_name():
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
