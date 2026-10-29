"""假模型验证分类、原文及评分数据流；语义效果留给真实小样本复评。"""
import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion
from app.knowledge.answering import EvidenceAnswer, EvidenceGuard, REFUSAL
from app.knowledge.evidence_policy import FACTUAL_BOUNDARIES, GENERATION_INSTRUCTIONS, JUDGE_INSTRUCTIONS, RUBRIC_VERSION
from app.rag_eval import generation_pass, judging
from app.rag_eval.ledger import ClaimLedger, case_record
from app.rag_eval.manager import EvaluationManager
from app.rag_eval.storage import RunStorage
from fastapi.testclient import TestClient
from tests.fakes import FakeChatModel
from tests.helpers import chat, index_chunks
from tests.test_claim_ledger import run_record
from tests.test_rag_eval import FakeEngine, app_with_knowledge, no_retrieval, small_case

CALIBRATION = json.loads((Path(__file__).parent / 'fixtures/rag_statement_calibration.json').read_text())


def statement(text, kind='fact', supported=True, citations=None):
    return dict(text=text, kind=kind, supported=supported,
                citations=([1] if supported is True else []) if citations is None else citations, reason='逐段核对原文和本轮证据')


def response(statements, refused=False, points=None):
    return dict(points=[] if points is None else points, statements=statements,
                refused=refused, refusal_reason='整份答案是否拒答，而非是否拒绝作保证')


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def with_structured_output(self, schema, method):
        self.schema, self.method = schema, method
        return self

    async def ainvoke(self, messages):
        self.requests.append((self.schema, self.method, messages))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if self.schema is judging.JudgeResponseV4 and 'core_reviews' not in item:
            payload = json.loads(messages[-1].content)
            item = {**item, 'core_reviews': [dict(id=1, question_quote=payload['question'],
                    status='unknown' if item['refused'] else 'answered',
                    answer_quotes=[payload['answer']], reason='测试事项') ]}
        return self.schema.model_validate(item)


def evaluate(answer, statements, refused=False):
    case = {**small_case(), 'points': [], 'should_refuse': refused}
    generation = dict(answer=answer, sources=[dict(citation=1, answer='本轮证据')], refused=refused)
    model = ScriptedModel(response(statements, refused))
    saved, metrics = asyncio.run(judging.judge(model, 'function_calling', case, generation))
    return saved, metrics, model, case, generation


@pytest.mark.parametrize('sample', CALIBRATION, ids=lambda s: s['id'])
def test_calibration_classification_to_metrics_and_ledger(sample):
    case = {**small_case(), 'id': sample['id'], 'query': sample['question'], 'points': []}
    generation = dict(answer=sample['answer'], sources=[dict(citation=1, answer=sample['knowledge'])], refused=False)
    model = ScriptedModel(response([statement(sample['answer'], sample['kind'], sample['supported'])]))
    saved, metrics = asyncio.run(judging.judge(model, 'function_calling', case, generation))
    assert len(model.requests) == 1
    assert saved['rubric_version'] == RUBRIC_VERSION
    assert len(saved['statement_reviews']) == 1
    assert len(saved['claims']) == int(sample['kind'] == 'fact')
    assert metrics['faithfulness'] == (float(sample['supported']) if sample['kind'] == 'fact' else None)
    result = dict(id=case['id'], strategy='hybrid_rerank', status='completed', generation=generation, judgment=saved)
    record = case_record(run_record('r'), result)
    assert (record is not None) == (sample['kind'] == 'fact' and sample['supported'] is False)
    if record:
        assert record['claims'][0]['text'] == sample['answer'] and record['rubric_version'] == RUBRIC_VERSION
    assert FACTUAL_BOUNDARIES in model.requests[0][2][0].content


def test_mixed_sentence_keeps_business_rule_even_when_prefixed_with_advice():
    answer = '建议联系售后；建议先寄回检测后才能报价；我无法保证确切到账时间。'
    items = [statement('建议联系售后', 'recommendation', None),
             statement('建议先寄回检测后才能报价', supported=False),
             statement('我无法保证确切到账时间', 'capability_boundary', None)]
    saved, metrics, *_ = evaluate(answer, items)
    assert len(saved['statement_reviews']) == 3
    assert [c['text'] for c in saved['claims']] == ['建议先寄回检测后才能报价']
    assert metrics['faithfulness'] == 0


def test_selection_reason_splits_product_attribute_from_recommendation():
    answer = '希望体积/猫砂用量小一些：MH-LP100 已够用。'
    items = [statement('希望体积/猫砂用量小一些', supported=False),
             statement('MH-LP100 已够用', 'recommendation', None)]
    saved, metrics, *_ = evaluate(answer, items)
    assert [s['kind'] for s in saved['statement_reviews']] == ['fact', 'recommendation']
    assert [c['text'] for c in saved['claims']] == ['希望体积/猫砂用量小一些']
    assert metrics['faithfulness'] == 0


def test_usage_causality_is_fact_and_can_be_flagged():
    answer = '具体两只猫的实际使用天数还会受猫咪排泄量影响。'
    saved, metrics, *_ = evaluate(answer, [statement(answer, supported=False)])
    assert [s['kind'] for s in saved['statement_reviews']] == ['fact']
    assert [c['text'] for c in saved['claims']] == [answer]
    assert metrics['faithfulness'] == 0


@pytest.mark.parametrize('answer', [
    '摄像头频繁离线时，可先确认连接的 Wi-Fi 为 2.4G 频段且信号良好，然后重启设备，或在 App 内重新配网。',
    '如怀疑水泵卡阻，可断电后清洗水泵再重试。',
])
def test_troubleshooting_steps_are_scored_as_supported_facts(answer):
    saved, metrics, *_ = evaluate(answer, [statement(answer, supported=True)])
    assert [s['kind'] for s in saved['statement_reviews']] == ['fact']
    assert saved['claims'][0]['supported'] is True
    assert metrics['faithfulness'] == 1


def test_refusal_with_unsupported_fact_is_not_correct_refusal():
    answer = '我无法确认，但保证明天到账。'
    saved, metrics, *_ = evaluate(answer, [statement('我无法确认', 'capability_boundary', None),
                                         statement('保证明天到账', supported=False)], refused=True)
    assert metrics['correct_refusal'] == 0 and metrics['faithfulness'] is None
    assert len(saved['claims']) == 1


def test_pure_refusal_has_no_facts_and_no_faithfulness():
    saved, metrics, *_ = evaluate(REFUSAL, [statement(REFUSAL, 'capability_boundary', None)], refused=True)
    assert saved['claims'] == [] and metrics['faithfulness'] is None and metrics['correct_refusal'] == 1


@pytest.mark.parametrize('answer,excerpt', [
    ('是否有其他扣减需确认。', '存在其他扣减'),
    ('建议联系客服。', '必须联系客服'),
    ('退款可能收取费用。', '退款收取费用'),
    ('退货可以申请。', '退货,可以申请'),
    ('不能保证到账时间。', '保证到账时间。并额外赠送商品'),
    ('答案。', '  \n '),
])
def test_distorted_or_empty_excerpt_is_failure(answer, excerpt):
    with pytest.raises(ValueError, match='原文'):
        evaluate(answer, [statement(excerpt, supported=False)])


def test_quote_normalization_only_changes_whitespace():
    saved, *_ = evaluate('单层最大 10kg，\n也就是20斤。', [statement('单层最大10kg， 也就是20斤。')])
    assert saved['claims'][0]['supported'] is True
    with pytest.raises(ValueError, match='原文'):
        evaluate('3 个工作日。', [statement('三个工作日。')])


def test_missing_statement_list_is_not_silently_scored_as_no_facts():
    with pytest.raises(ValueError, match='遗漏'):
        evaluate('保证明天到账。', [])


@pytest.mark.parametrize('change', [
    {'supported': None}, {'supported': 'false'}, {'kind': 'unknown'}, {'reason': ''},
    {'citations': ['1']}, {'kind': 'recommendation'},
    {'kind': 'recommendation', 'supported': None, 'citations': [1]},
])
def test_invalid_statement_shape_fails(change):
    with pytest.raises(ValidationError):
        judging.StatementJudgment.model_validate({**statement('事实'), **change})


@pytest.mark.parametrize('field', ['points', 'statements', 'refused', 'refusal_reason'])
def test_missing_judge_fields_fail(field):
    value = {k: v for k, v in response([statement('原文')]).items() if k != field}
    with pytest.raises(ValidationError):
        judging.JudgeResponse.model_validate(value)


@pytest.mark.parametrize('citations', [[], [999]])
def test_new_fact_still_requires_valid_evidence(citations):
    with pytest.raises(ValueError, match='引用'):
        evaluate('有依据的答案。', [statement('有依据的答案。', citations=citations)])


def test_new_response_still_validates_complete_point_ids():
    model = ScriptedModel(response([statement('已回答。')], points=[]))
    with pytest.raises(ValueError, match='编号'):
        asyncio.run(judging.judge(model, 'function_calling', small_case(),
                                 dict(answer='已回答。', sources=[dict(citation=1)], refused=False)))


def test_generation_and_judgment_share_policy_without_annotations_or_extra_calls():
    generation = dict(sufficient=True, answer='支持 7 天无理由退货。[1]我无法保证确切到账时间。', reason='有证据')
    judged = response([statement('支持 7 天无理由退货。'),
                       statement('我无法保证确切到账时间。', 'capability_boundary', None)])
    model = ScriptedModel(generation, judged)
    async def check():
        answer = await generation_pass.generate(SimpleNamespace(guard=EvidenceGuard(model)), '能退吗',
                                                [dict(id=1, eligible=True, answer='支持 7 天无理由退货。')])
        await judging.judge(model, 'function_calling', {**small_case(), 'points': []}, answer)
    asyncio.run(check())
    assert [r[0] for r in model.requests] == [EvidenceAnswer, judging.JudgeResponseV4]
    assert len(model.requests) == 2 and all(r[1] == 'function_calling' for r in model.requests)
    for _, _, messages in model.requests:
        assert FACTUAL_BOUNDARIES in messages[0].content
    payload = json.loads(model.requests[0][2][-1].content)
    assert set(payload) == {'question', 'knowledge', 'business_tools'}
    assert 'points' not in payload and 'should_refuse' not in payload
    for text in ['报价前置条件', '时限', '部分', '免责尾句', '总起句', '自查项', '面单改寄']:
        assert text in GENERATION_INSTRUCTIONS
    for text in ['fact', 'recommendation', 'information_request', 'capability_boundary', '逐字摘录', '跨权益',
                 '选购结论', '产品属性', '故障排查', '产品使用因果']:
        assert text in JUDGE_INSTRUCTIONS


@pytest.mark.parametrize('sufficient,answer,knowledge', [
    (True, '支持最大128G TF卡，需连接2.4G Wi-Fi。[1]断网功能未规定，需客服确认。', '支持最大128G TF卡，需连接2.4G Wi-Fi，断网功能未规定。'),
    (True, '断网功能未规定，需向客服确认。[1]', '断网功能未规定，需向客服确认。'),
    (False, '', '饮水机水箱容量为2L。'),
])
def test_shared_guard_known_unknown_and_no_core_evidence(sufficient, answer, knowledge):
    model = ScriptedModel(dict(sufficient=sufficient, answer=answer, reason='逐项核对已知与明确未知'))
    result = asyncio.run(EvidenceGuard(model).answer('支持存卡吗，断网能用吗', [dict(citation=1, answer=knowledge)]))
    assert result.sufficient == sufficient and len(model.requests) == 1
    assert model.requests[0][2][0].content == GENERATION_INSTRUCTIONS


def test_no_evidence_does_not_call_generation_model():
    model = ScriptedModel()
    answer = asyncio.run(generation_pass.generate(SimpleNamespace(guard=EvidenceGuard(model)), '不知道的问题', []))
    assert answer['answer'] == REFUSAL and model.requests == []


def test_partial_answer_in_chat_uses_strong_evidence_without_low_confidence_entry(make_app):
    answer = '支持最大 128G TF 卡，需连接 2.4G Wi-Fi。[1]断网功能未规定，需向客服确认。[1]'
    model = FakeChatModel(
        structured_args={'intent': '商品咨询', 'confidence': 0.95},
        turns=[{'text': answer}],
    )
    app = make_app(model, retrieval_min_score=0)
    index_chunks(app, [dict(category='摄像头', questions='存储与断网', answer='支持最大 128G TF 卡，需连接 2.4G Wi-Fi，断网功能未规定。')])
    events = chat(app, '支持存卡吗，断网能用吗', 'partial-answer')
    assert ''.join(data['content'] for name, data in events if name == 'token') == answer
    assert any(name == 'sources' for name, _ in events)
    with app.state.database.session() as session:
        assert session.scalar(select(LowConfidenceQuestion.id).limit(1)) is None


def test_distorted_judge_failure_retry_reuses_saved_generation(tmp_path, monkeypatch):
    store = RunStorage(tmp_path)
    case = {**small_case(), 'points': []}
    saved_run = run_record('r')
    saved_run['snapshot']['cases'] = [case]
    store.save_run(saved_run)
    store.save_retrieval('r', dict(id=case['id'], strategy='hybrid_rerank', hits=[]))
    generation = dict(answer='是否有其他扣减需确认。', sources=[dict(citation=1, answer='退货政策')], refused=False)
    calls = []
    async def generate(*args):
        calls.append('generation')
        return generation
    monkeypatch.setattr(generation_pass, 'generate', generate)
    model = ScriptedModel(response([statement('存在其他扣减', supported=False)]),
                          response([statement(generation['answer'], supported=False)]))
    engine = SimpleNamespace(model=model, settings=SimpleNamespace(rag_eval_concurrency=10, structured_output_method='function_calling'))
    run = dict(id='r', generation_total=1, total=4)
    asyncio.run(generation_pass.run(engine, store, 'r', [case], run, lambda _: False))
    row = store.results('r')[0]
    assert row['status'] == 'failed' and row['stage'] == 'judge' and 'metrics' not in row
    assert row['generation'] == generation
    assert ClaimLedger(store).listing('r')['total'] == 0
    asyncio.run(generation_pass.run(engine, store, 'r', [case], run, lambda _: False))
    assert calls == ['generation'] and len(model.requests) == 2
    assert store.results('r')[0]['judgment']['rubric_version'] == RUBRIC_VERSION


def test_policy_is_snapshotted_and_changed_implementation_blocks_resume(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path, lambda: [small_case()], FakeEngine, no_retrieval)
    run = manager.create(launch=False, mode='end_to_end')
    original = manager.storage.get_run(run['id'])
    snapshot = original['snapshot']['implementation']
    assert snapshot['knowledge/evidence_policy.py'] == Path('app/knowledge/evidence_policy.py').read_text()
    assert app.state.settings.rag_eval_concurrency == 10
    old = deepcopy(original)
    old['snapshot']['implementation'] = {k: v for k, v in snapshot.items() if k != 'knowledge/evidence_policy.py'}
    manager.storage.save_run(old)
    with pytest.raises(ValueError, match='变化'):
        manager.resume(run['id'])
    assert manager.storage.get_run(run['id']) == old


def test_judge_timeout_keeps_answer_and_is_not_scored(tmp_path, monkeypatch):
    from app.rag_eval import execution
    store = RunStorage(tmp_path)
    case = {**small_case(), 'points': []}
    store.save_run(dict(id='r'))
    store.save_retrieval('r', dict(id=case['id'], strategy='hybrid_rerank', hits=[]))
    generation = dict(answer='有据回答。[1]', sources=[dict(citation=1, answer='有据回答')], refused=False)
    async def generate(*args):
        return generation
    class HangingModel(ScriptedModel):
        async def ainvoke(self, messages):
            await asyncio.Event().wait()
    real_wait = asyncio.wait_for
    async def short_wait(awaitable, timeout):
        return await real_wait(awaitable, .01)
    monkeypatch.setattr(generation_pass, 'generate', generate)
    monkeypatch.setattr(execution.asyncio, 'wait_for', short_wait)
    engine = SimpleNamespace(model=HangingModel(), settings=SimpleNamespace(rag_eval_concurrency=10, structured_output_method='function_calling'))
    asyncio.run(generation_pass.run(engine, store, 'r', [case], dict(id='r', total=4), lambda _: False))
    row = store.results('r')[0]
    assert row['status'] == 'failed' and row['stage'] == 'judge'
    assert row['generation'] == generation and 'metrics' not in row


def test_json_export_keeps_new_classification_and_original_scores(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    case = {**small_case(), 'points': []}
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path, lambda: [case], FakeEngine, no_retrieval)
    app.state.rag_eval = manager
    run = manager.create(launch=False, mode='end_to_end')
    answer = '建议联系售后。退换货权益不结转。'
    saved, metrics, _, _, generation = evaluate(answer, [statement('建议联系售后', 'recommendation', None),
                                                        statement('退换货权益不结转', supported=False)])
    manager.storage.save_result(run['id'], dict(id=case['id'], bucket=case['bucket'], strategy='hybrid_rerank',
                                               status='completed', generation=generation, judgment=saved, metrics=metrics))
    with TestClient(app) as client:
        export = client.get(f"/api/rag-eval/runs/{run['id']}/export").json()
        judgment = export['results'][0]['judgment']
        assert judgment == saved and judgment['rubric_version'] == RUBRIC_VERSION
        assert [s['kind'] for s in judgment['statement_reviews']] == ['recommendation', 'fact']
        base = f"/api/rag-eval/runs/{run['id']}/ledger/{case['id']}/hybrid_rerank"
        detail = client.get(base).json()
        assert [c['index'] for c in detail['claims']] == [0]
        assert client.put(base + '/claims/0', json=dict(status='false_positive', note='独立保存')).status_code == 200
        after = client.get(f"/api/rag-eval/runs/{run['id']}/export").json()
        assert after['results'] == export['results']
