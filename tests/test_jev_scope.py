"""通过生产工厂与节点验证范围判断、一次复判和资源清理。"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.intent import INTENT_CRITERIA, SCOPE_QUESTION
from app.agent.workflow import OTHER_REPLY, SCOPE_FALLBACK, WorkflowNodes, route_for_intent
from app.config import Settings
from app.model import build_intent_model
from tests.fakes import FakeChatModel
from tests.test_jev_intent import decision, jev_http, settings
from tests.test_workflow_nodes import turn_state

CONFIG = {'intent_backend': 'jev_scope', 'jev_api_key': 'jev-test-secret'}


def scoped(label='退款退货', probability=.9):
    payload = decision(label)
    payload['answers']['in_scope'] = {'type': 'noul', 'noul': probability}
    return payload


def setup(make_app, model=None, **kwargs):
    app = make_app(model or FakeChatModel(), **CONFIG)
    nodes = WorkflowNodes(model=app.state.chat_model, intent_model=app.state.intent_model,
                          knowledge=app.state.knowledge, database=app.state.database, **kwargs)
    return app, nodes


@pytest.mark.parametrize('label', list(INTENT_CRITERIA))
def test_in_scope_uses_one_bundled_request_without_chat_classification(make_app, jev_http, label):
    requests, transports = jev_http(lambda _: httpx.Response(200, json=scoped(label)))
    app, nodes = setup(make_app)
    result = asyncio.run(nodes.classify_intent(turn_state('本店的月球造型猫窝')))
    assert result['intent'] == label and result['route'] == route_for_intent(label).value
    trace = result['trace']
    assert trace['intent_backend'] == 'jev_scope'
    assert trace['intent_scope_probability'] == .9 and trace['intent_scope_action'] == 'accept_scope'
    assert trace['intent_confidence_source'] == 'choice'
    assert not trace['intent_fallback_used'] and not app.state.chat_model.structured_seen
    assert len(requests) == 1 and all(t.closed for t in transports)
    questions = json.loads(requests[0].content)['questions']
    assert set(questions) == {'intent', 'in_scope'}
    assert questions['in_scope'] == SCOPE_QUESTION


@pytest.mark.parametrize('probability', [0, .3])
def test_out_of_scope_overrides_refund_and_keeps_candidate_diagnostics(make_app, jev_http, probability):
    jev_http(lambda _: httpx.Response(200, json=scoped('退款退货', probability)))
    app, nodes = setup(make_app)
    update = asyncio.run(nodes.classify_intent(turn_state('外星商城怎么退款')))
    assert update['intent'] == '其他' and update['route'] == '固定话术'
    assert update['intent_confidence'] == 1 - probability
    trace = update['trace']
    assert trace['intent_status'] == 'classified'
    assert trace['intent_scope_action'] == 'reject_scope'
    assert trace['intent_candidate'] == '退款退货'
    assert trace['intent_candidate_confidence'] == .8 and trace['intent_confidence_source'] == 'scope'
    assert not app.state.chat_model.structured_seen


@pytest.mark.parametrize('probability,expected_fallback', [(.3, False), (.31, True), (.5, True), (.69, True), (.7, False)])
def test_uncertain_scope_rechecks_once_and_accumulates_both_usages(make_app, jev_http, probability, expected_fallback):
    requests, _ = jev_http(lambda _: httpx.Response(200, json=scoped('退款退货', probability)))
    model = FakeChatModel(structured_args={'intent': '订单', 'confidence': .95},
                          structured_usage={'input_tokens': 5, 'output_tokens': 1, 'total_tokens': 6})
    _, nodes = setup(make_app, model)
    state = turn_state('帮我看下订单', token_usage={'input_tokens': 7, 'output_tokens': 2, 'total_tokens': 9})
    result = asyncio.run(nodes.classify_intent(state))
    assert result['trace']['intent_fallback_used'] == expected_fallback
    assert model.structured_calls == int(expected_fallback) and len(requests) == 1
    if expected_fallback:
        assert result['intent'] == '订单'
        assert result['trace']['intent_confidence_source'] == 'chat_fallback'
        assert result['trace']['intent_scope_action'] == 'uncertain'
        assert result['token_usage'] == {'input_tokens': 112, 'output_tokens': 23, 'total_tokens': 135}
    else:
        assert result['token_usage'] == {'input_tokens': 107, 'output_tokens': 22, 'total_tokens': 129}


@pytest.mark.parametrize('failure', ['missing', 'nan', 'boolean', 'wrong_type', 'http', 'timeout'])
def test_primary_failure_falls_back_once_without_exposing_upstream_body(make_app, jev_http, failure):
    payload = scoped()
    if failure == 'missing': payload['answers'].pop('in_scope')
    if failure == 'nan': payload['answers']['in_scope']['noul'] = float('nan')
    if failure == 'boolean': payload['answers']['in_scope']['noul'] = True
    if failure == 'wrong_type': payload['answers']['in_scope']['type'] = 'choice'
    def handler(request):
        if failure == 'http': return httpx.Response(503, text='jev-test-secret')
        if failure == 'timeout': raise httpx.ReadTimeout('jev-test-secret', request=request)
        return httpx.Response(200, content=json.dumps(payload))
    requests, _ = jev_http(handler)
    model = FakeChatModel(structured_args={'intent': '闲聊', 'confidence': .9})
    _, nodes = setup(make_app, model)
    result = asyncio.run(nodes.classify_intent(turn_state('你好')))
    assert result['intent'] == '闲聊' and result['trace']['intent_status'] == 'classified'
    assert result['trace']['intent_scope_action'] == 'primary_failed'
    assert result['trace']['intent_primary_error']
    assert result['trace']['intent_fallback_used']
    assert len(requests) == model.structured_calls == 1
    assert 'jev-test-secret' not in json.dumps(result)


def test_both_failures_keep_primary_usage_and_end_as_other(make_app, jev_http):
    jev_http(lambda _: httpx.Response(200, json=scoped(probability=.5)))
    _, nodes = setup(make_app, FakeChatModel(fail=True))
    update = asyncio.run(nodes.classify_intent(turn_state('看看这个')))
    assert update['intent'] == '其他' and update['trace']['intent_status'] == 'fallback'
    assert update['trace']['intent_fallback_used']
    assert update['token_usage'] == {'input_tokens': 100, 'output_tokens': 20, 'total_tokens': 120}


def test_fallback_timeout_cancels_and_preserves_primary_usage(make_app, jev_http):
    jev_http(lambda _: httpx.Response(200, json=scoped(probability=.5)))
    cancelled = []
    class Hanging(FakeChatModel):
        def with_structured_output(self, *args, **kwargs):
            async def run(messages):
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.append(True)
            return SimpleNamespace(ainvoke=run)
    app, nodes = setup(make_app, Hanging())
    app.state.intent_model.fallback_timeout_seconds = .01
    result = asyncio.run(nodes.classify_intent(turn_state('看看这个')))
    assert result['intent'] == '其他' and '超时' in result['trace']['intent_error']
    assert result['token_usage']['total_tokens'] == 120 and cancelled == [True]


def test_external_cancel_propagates_and_closes_http(make_app, jev_http):
    entered, ended = [], []
    async def hanging(_):
        entered.append(True)
        try:
            await asyncio.sleep(60)
        finally:
            ended.append(True)
    _, transports = jev_http(hanging)
    _, nodes = setup(make_app)
    async def run():
        task = asyncio.create_task(nodes.classify_intent(turn_state('你好')))
        while not entered:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())
    assert ended == [True] and all(t.closed for t in transports)


def test_scope_config_requires_key_and_uses_original_custom_fallback_model(monkeypatch):
    with pytest.raises(ValueError, match='JEV_API_KEY'):
        settings(intent_backend='jev_scope', jev_api_key='')
    calls = []
    fallback = FakeChatModel()
    def build(config, *, model_name):
        calls.append(model_name)
        return fallback
    monkeypatch.setattr('app.model.build_chat_model', build)
    classifier = build_intent_model(settings(**CONFIG, intent_model='custom-intent'), FakeChatModel())
    assert classifier.fallback.model is fallback and calls == ['custom-intent']
    from scripts.evaluate_jev_guards import SCOPE_QUESTION as tested_question
    assert SCOPE_QUESTION['instructions'] == tested_question['instructions']
    assert SCOPE_QUESTION['criteria']['false'] == tested_question['criteria']['false']
    assert SCOPE_QUESTION['criteria']['true'].endswith(tested_question['criteria']['true'])
    assert '建工单' in SCOPE_QUESTION['criteria']['true']  # 第八章新增明确人工诉求。


def test_outside_chat_finishes_without_retrieval_or_agent(make_app, jev_http):
    from tests.helpers import parse_sse
    jev_http(lambda _: httpx.Response(200, json=scoped(probability=.01)))
    model = FakeChatModel()
    app = make_app(model, **CONFIG)
    with TestClient(app) as client:
        response = client.post('/chat/stream', json={'message': '火星商城退款', 'session_id': 'scope-out'})
        events = parse_sse(response.text)
        state = client.portal.call(app.state.agent_runtime.graph.aget_state,
                                   {'configurable': {'thread_id': 'scope-out'}}).values
    assert [name for name, _ in events] == ['session', 'token', 'done']
    assert state['intent'] == '其他' and state['trace']['intent_backend'] == 'jev_scope'
    assert model.structured_calls == 1 and not model.bind_calls  # 只做指代消解。
    assert state['final_answer'] == SCOPE_FALLBACK
    assert state['stop_reason'] == 'out_of_scope_fixed_reply'


def test_vague_other_inside_scope_still_asks_for_details(make_app, jev_http):
    jev_http(lambda _: httpx.Response(200, json=scoped('其他', .5)))
    app, nodes = setup(make_app)
    state = turn_state('那个东西')
    state.update(asyncio.run(nodes.classify_intent(state)))
    update = nodes.script_reply(state)
    assert update['final_answer'] == OTHER_REPLY and update['stop_reason'] == 'other_fixed_reply'


def test_live_preflight_does_not_mask_bad_jev_with_successful_fallback(make_app, jev_http):
    from scripts.evaluate_intents import IntentPreflightError, run_live_evaluation
    requests, _ = jev_http(lambda _: httpx.Response(401, text='jev-test-secret'))
    model = FakeChatModel(structured_args={'intent': '闲聊', 'confidence': .9})
    _, nodes = setup(make_app, model)
    with pytest.raises(IntentPreflightError, match='HTTP 401'):
        asyncio.run(run_live_evaluation([], nodes))
    assert len(requests) == model.structured_calls == 1


def test_external_cancel_during_fallback_propagates(make_app, jev_http):
    jev_http(lambda _: httpx.Response(200, json=scoped(probability=.5)))
    entered, cancelled = [], []
    class Hanging(FakeChatModel):
        def with_structured_output(self, *args, **kwargs):
            async def run(messages):
                entered.append(True)
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.append(True)
            return SimpleNamespace(ainvoke=run)
    _, nodes = setup(make_app, Hanging())
    async def run():
        task = asyncio.create_task(nodes.classify_intent(turn_state('你好')))
        while not entered:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())
    assert cancelled == [True]


def test_primary_stage_timeout_falls_back_once_and_closes_http(make_app, jev_http):
    ended = []
    async def hanging(_):
        try:
            await asyncio.sleep(60)
        finally:
            ended.append(True)
    requests, transports = jev_http(hanging)
    model = FakeChatModel(structured_args={'intent': '闲聊', 'confidence': .9})
    app, nodes = setup(make_app, model)
    app.state.intent_model.primary_timeout_seconds = .01
    update = asyncio.run(nodes.classify_intent(turn_state('你好')))
    assert update['intent'] == '闲聊' and update['trace']['intent_fallback_used']
    assert update['trace']['intent_primary_error'] == 'Jev 范围主判超时'
    assert len(requests) == model.structured_calls == 1
    assert ended == [True] and all(t.closed for t in transports)
