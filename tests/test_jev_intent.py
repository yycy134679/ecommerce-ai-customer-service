"""通过生产工厂和分类节点验证 Jev；仅在 HTTP 传输处模拟服务。"""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from app.agent.intent import INTENT_CRITERIA, JevIntentClassifier
from app.agent.workflow import WorkflowNodes, route_for_intent
from app.config import Settings
from app.model import build_intent_model
from tests.fakes import FakeChatModel
from tests.test_workflow_nodes import turn_state


JEV_CONFIG = {"intent_backend": "jev", "jev_api_key": "jev-test-secret"}


def settings(**overrides):
    return Settings(_env_file=None, **{
        "llm_base_url": "http://chat.test/v1", "llm_api_key": "chat-test-secret",
        "llm_model": "chat-model", "database_url": "sqlite:///:memory:", "model_context_window": 128000,
        "embedding_api_key": "embedding-test", **overrides,
    })


def decision(label="物流", *, confidence=.8):
    probability = (1 + (len(INTENT_CRITERIA) - 1) * confidence) / len(INTENT_CRITERIA)
    return {
        "model": "typesafe/jev-1.14-test", "provider": "TypeSafe",
        "answers": {"intent": {
            "type": "choice", "choice": label, "confidence": confidence,
            "probabilities": {key: probability if key == label else (1 - probability) / (len(INTENT_CRITERIA) - 1)
                              for key in INTENT_CRITERIA},
        }},
        "usage": {"input_tokens": 100, "output_tokens": 20, "cost": .0000042},
        "extra": "允许新增元数据",
    }


@pytest.fixture
def jev_http(monkeypatch):
    import app.tools.mcp_client  # noqa: F401  # 在替换 httpx.AsyncClient 前加载 MCP 类型注解。
    original = httpx.AsyncClient
    requests, transports = [], []

    def install(handler):
        class Transport(httpx.MockTransport):
            closed = False

            async def aclose(self):
                self.closed = True
                await super().aclose()

        async def dispatch(request):
            requests.append(request)
            result = handler(request)
            return await result if hasattr(result, "__await__") else result

        def client(**kwargs):
            transport = Transport(dispatch)
            transports.append(transport)
            return original(**{**kwargs, "transport": transport})

        monkeypatch.setattr(httpx, "AsyncClient", client)
        return requests, transports

    return install


def nodes_for(make_app, **kwargs):
    app = make_app(FakeChatModel(), **JEV_CONFIG)
    nodes = WorkflowNodes(settings=app.state.settings, model=app.state.chat_model, intent_model=app.state.intent_model,
                          database=app.state.database, knowledge=app.state.knowledge, **kwargs)
    return app, nodes


@pytest.mark.parametrize("label", list(INTENT_CRITERIA))
def test_jev_decision_uses_complete_query_and_fixed_route(make_app, jev_http, label):
    requests, transports = jev_http(lambda _: httpx.Response(200, json=decision(label)))
    app = make_app(FakeChatModel(), **JEV_CONFIG, jev_base_url="https://decisions.test/api/",
                   jev_model="typesafe/jev-1.14", intent_model="unused-chat-classifier")
    nodes = WorkflowNodes(settings=app.state.settings, model=app.state.chat_model, intent_model=app.state.intent_model,
                          knowledge=app.state.knowledge, database=app.state.database,
                          recent_message_limit=2)
    state = turn_state("它呢", resolved_query="订单 1001 的物流到哪了", messages=[
        HumanMessage(content="很早的问题"), HumanMessage(content="查订单 1001"),
        ToolMessage(content="不应传递的工具数据", tool_call_id="private"),
        AIMessage(content="已发货"), HumanMessage(content="它呢"),
    ])
    update = asyncio.run(nodes.classify_intent(state))
    assert update["intent"] == label
    assert update["route"] == route_for_intent(label).value
    assert update["intent_confidence"] == .8
    trace = update["trace"]
    assert trace["intent_backend"] == "jev"
    assert trace["intent_request_model"] == "typesafe/jev-1.14"
    assert trace["intent_actual_model"] == "typesafe/jev-1.14-test"
    assert trace["intent_probabilities"] == decision(label)["answers"]["intent"]["probabilities"]
    assert trace["intent_elapsed_ms"] >= 0 and trace["intent_cost"] == .0000042
    assert trace["intent_status"] == "classified"
    assert len(requests) == 1 and all(t.closed for t in transports)
    request = requests[0]
    assert str(request.url) == "https://decisions.test/api/alpha/decisions"
    assert request.headers["Authorization"] == "Bearer jev-test-secret"
    body = json.loads(request.content)
    assert body["model"] == "typesafe/jev-1.14"
    assert body["state"] == {"当前完整问题": "订单 1001 的物流到哪了", "近期对话": [
        {"role": "user", "content": "查订单 1001"}, {"role": "assistant", "content": "已发货"},
    ]}
    assert body["questions"]["intent"]["criteria"] == INTENT_CRITERIA
    assert body["questions"]["intent"]["type"] == "choice"
    assert not app.state.chat_model.structured_seen


@pytest.mark.parametrize("config, message", [
    ({"jev_api_key": " "}, "JEV_API_KEY"),
    ({"jev_base_url": "file:///tmp/socket"}, "JEV_BASE_URL"),
    ({"jev_base_url": "https://user:pass@host/api"}, "JEV_BASE_URL"),
    ({"jev_base_url": "https://host/api?key=secret"}, "JEV_BASE_URL"),
    ({"jev_model": " "}, "JEV_MODEL"),
    ({"intent_backend": "unknown"}, "intent_backend"),
])
def test_jev_requires_valid_local_configuration(config, message):
    with pytest.raises(ValidationError, match=message):
        settings(**{**JEV_CONFIG, **config})


def test_default_backend_and_reverting_keep_existing_chat_model():
    sentinel = object()
    assert build_intent_model(settings(), sentinel) is sentinel
    assert build_intent_model(settings(intent_backend="chat", jev_api_key="", jev_base_url=""), sentinel) is sentinel
    assert build_intent_model(settings(intent_model="independent-model"), sentinel).model_name == "independent-model"
    assert isinstance(build_intent_model(settings(**JEV_CONFIG), sentinel), JevIntentClassifier)
    reverted = settings(**{**JEV_CONFIG, "intent_backend": "chat"})
    assert build_intent_model(reverted, sentinel) is sentinel


@pytest.mark.parametrize("failure", ["connect", "http_timeout", 401, 429, 500, "json", "empty",
    "missing_answer", "wrong_type", "unknown", "confidence", "nan", "probabilities",
    "missing_probability", "negative_probability", "infinite_probability", "wrong_winner"])
def test_jev_failure_is_other_without_retry_or_secret_leak(make_app, jev_http, failure, caplog):
    payload = decision()
    answer = payload["answers"]["intent"]
    if failure == "missing_answer": payload["answers"] = {}
    if failure == "wrong_type": answer["type"] = "score"
    if failure == "unknown": answer["choice"] = "新增出口"
    if failure == "confidence": answer["confidence"] = 2
    if failure == "nan": answer["confidence"] = float("nan")
    if failure == "probabilities": answer["probabilities"] = {key: 1 for key in INTENT_CRITERIA}
    if failure == "missing_probability": answer["probabilities"].pop("其他")
    if failure == "negative_probability": answer["probabilities"]["其他"] = -.1
    if failure == "infinite_probability": answer["probabilities"]["其他"] = float("inf")
    if failure == "wrong_winner": answer["choice"] = "其他"

    def handler(request):
        if failure == "connect": raise httpx.ConnectError("jev-test-secret", request=request)
        if failure == "http_timeout": raise httpx.ReadTimeout("jev-test-secret", request=request)
        if isinstance(failure, int): return httpx.Response(failure, text="jev-test-secret")
        if failure == "json": return httpx.Response(200, text="jev-test-secret")
        if failure == "empty": return httpx.Response(200, json=[])
        return httpx.Response(200, content=json.dumps(payload))

    requests, transports = jev_http(handler)
    app, nodes = nodes_for(make_app)
    state = turn_state("查询物流", trace={"intent_probabilities": {"old": 1}, "intent_actual_model": "old"})
    update = asyncio.run(nodes.classify_intent(state))
    assert update["intent"] == "其他" and update["route"] == "固定话术"
    assert update["intent_confidence"] is None
    assert update["trace"]["intent_status"] == "fallback"
    assert update["trace"]["intent_probabilities"] is None
    assert update["trace"]["intent_backend"] == "jev"
    assert update["trace"]["intent_error"]
    assert "jev-test-secret" not in json.dumps(update, ensure_ascii=False)
    assert "jev-test-secret" not in caplog.text
    assert len(requests) == 1 and all(t.closed for t in transports)
    assert not app.state.chat_model.structured_seen


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_and_cancel_close_http_request(make_app, jev_http, cancel):
    entered, finished = [], []

    async def hanging(_):
        entered.append(True)
        try:
            await asyncio.sleep(60)
        finally:
            finished.append(True)

    requests, transports = jev_http(hanging)
    _, nodes = nodes_for(make_app, intent_timeout_seconds=.02)

    async def run():
        task = asyncio.create_task(nodes.classify_intent(turn_state("你好")))
        if cancel:
            while not entered:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            result = await task
            assert "超时" in result["trace"]["intent_error"]
            assert result["trace"]["intent_status"] == "fallback"

    asyncio.run(run())
    assert len(requests) == 1 and finished == [True]
    assert transports and all(t.closed for t in transports)


@pytest.mark.parametrize("raw_usage", [None, {"input_tokens": 100},
    {"input_tokens": -1, "output_tokens": 3}, {"input_tokens": True, "output_tokens": 3},
    {"input_tokens": 100, "output_tokens": 20}])
def test_usage_accumulates_once_and_missing_usage_is_not_invented(make_app, jev_http, raw_usage):
    payload = decision(confidence=.1)
    payload["usage"] = raw_usage
    jev_http(lambda _: httpx.Response(200, json=payload))
    _, nodes = nodes_for(make_app)
    state = turn_state("到哪了", token_usage={"input_tokens": 7, "output_tokens": 2, "total_tokens": 9})
    update = asyncio.run(nodes.classify_intent(state))
    assert update["intent"] == "物流" and update["intent_confidence"] == .1
    if raw_usage == {"input_tokens": 100, "output_tokens": 20}:
        assert update["token_usage"] == {"input_tokens": 107, "output_tokens": 22, "total_tokens": 129}
        assert update["trace"]["token_usage"] == update["token_usage"]
    else:
        assert "token_usage" not in update


def test_new_turn_resets_jev_diagnostics_on_failure(make_app, jev_http):
    replies = iter([httpx.Response(200, json=decision("闲聊")), httpx.Response(503)])
    jev_http(lambda _: next(replies))
    app = make_app(FakeChatModel(), **JEV_CONFIG)
    with TestClient(app) as client:
        first = client.portal.call(app.state.agent_runtime.run_turn, "diagnostics", "你好")
        second = client.portal.call(app.state.agent_runtime.run_turn, "diagnostics", "你好")
    assert first["trace"]["intent_probabilities"]
    assert second["trace"]["intent_probabilities"] is None
    assert second["trace"]["intent_actual_model"] is None
    assert second["trace"]["intent_cost"] is None


@pytest.mark.parametrize("address", ["https://[bad", "https://host:bad/api", "https://host:99999/api", "https://bad host/api"])
def test_invalid_jev_address_is_reported_before_requests(address):
    with pytest.raises(ValidationError, match="JEV_BASE_URL"):
        settings(**JEV_CONFIG, jev_base_url=address)


def test_load_settings_reports_missing_jev_key_without_dumping_secrets(tmp_path, monkeypatch):
    from app.config import load_settings
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "EMBEDDING_API_KEY",
                "DATABASE_URL", "INTENT_BACKEND", "JEV_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text("\n".join([
        "LLM_BASE_URL=https://chat.test/v1", "LLM_API_KEY=chat-should-not-leak",
        "LLM_MODEL=chat", "EMBEDDING_API_KEY=embedding-should-not-leak",
        "DATABASE_URL=sqlite:///:memory:", "INTENT_BACKEND=jev", "JEV_API_KEY=",
    ]))
    with pytest.raises(RuntimeError, match="JEV_API_KEY") as error:
        load_settings(str(env))
    assert "should-not-leak" not in str(error.value)
