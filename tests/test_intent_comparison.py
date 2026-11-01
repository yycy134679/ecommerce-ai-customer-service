"""配对测评只验证外部顺序、计分、失败留存和输入保护。"""
import asyncio
import json
from collections import Counter

import pytest

from scripts.compare_intents import build_report, execute, latency, load_cases, main, schedule, summarize


def cases():
    return [
        {'id': 'a', 'text': '它到哪了', 'resolved_query': '订单 1001 到哪了', 'label': '物流',
         'history': [], 'group': 'existing60', 'pipeline': True},
        {'id': 'b', 'text': '帮我写诗', 'resolved_query': '帮我写诗', 'label': '其他',
         'history': [], 'group': 'new40', 'pipeline': False},
    ]


class Workflow:
    def __init__(self, *, fail_probe=False):
        self.calls = []
        self.fail_probe = fail_probe

    async def resolve_coreference(self, state):
        self.calls.append(('coreference', state['user_message']))
        return {'resolved_query': '生产指代补全', 'trace': {'coreference_status': 'resolved'}}

    async def classify_intent(self, state):
        self.calls.append(('classification', state['resolved_query']))
        success = not self.fail_probe
        label = '其他' if state['user_message'] == '帮我写诗' else '物流'
        return {'intent': label, 'intent_confidence': .8, 'trace': {
            'intent_status': 'classified' if success else 'fallback',
            'intent_error': None if success else 'Jev HTTP 401',
            'intent_actual_model': 'fixed-model', 'intent_request_model': 'fixed-model',
        }}


def run():
    workflows = {key: Workflow() for key in ('chat', 'jev')}
    records = []
    tasks = schedule(cases(), 3, 42)
    assert asyncio.run(execute(workflows, cases(), tasks, records.append)) == 'completed'
    return workflows, records


def test_schedule_is_reproducible_paired_and_balanced():
    rows = load_cases(__import__('pathlib').Path('evaluations/intents/jev-comparison-100.jsonl'))
    assert len(rows) == 100
    assert Counter(row['group'] for row in rows) == {'existing60': 60, 'new40': 40}
    assert set(Counter(row['label'] for row in rows if row['group'] == 'new40').values()) == {5}
    tasks = schedule(rows, 3, 20261025)
    assert tasks == schedule(rows, 3, 20261025)
    assert len(tasks) == 640 and sum(task['stage'] == 'pipeline' for task in tasks) == 40
    first = Counter()
    for index in range(0, len(tasks), 2):
        left, right = tasks[index:index+2]
        assert (left['stage'], left['round'], left['id']) == (right['stage'], right['round'], right['id'])
        assert {left['backend'], right['backend']} == {'chat', 'jev'}
        first[left['backend']] += 1
    assert first['chat'] == first['jev']


def test_classification_receives_same_fixed_input_and_pipeline_uses_live_coreference():
    workflows, records = run()
    assert len([row for row in records if row['stage'] == 'preflight']) == 2
    assert len([row for row in records if row['stage'] == 'classification']) == 12
    for workflow in workflows.values():
        assert workflow.calls.count(('classification', '订单 1001 到哪了')) == 3
        assert workflow.calls.count(('classification', '帮我写诗')) == 3
        assert workflow.calls.count(('coreference', '它到哪了')) == 1
        assert workflow.calls.count(('classification', '生产指代补全')) == 1


def test_failed_preflight_stops_before_any_dataset_call():
    chat, jev = Workflow(), Workflow(fail_probe=True)
    records = []
    result = asyncio.run(execute({'chat': chat, 'jev': jev}, cases(), schedule(cases(), 3, 42), records.append))
    assert result == 'preflight_failed'
    assert len(records) == 2 and all(row['stage'] == 'preflight' for row in records)
    assert len(chat.calls) == len(jev.calls) == 1
    report = build_report(records, {'rounds': 3}, result)
    assert report['classification']['all'] == {'chat': None, 'jev': None}
    assert report['formal_requests_completed'] == 0


def test_failure_is_wrong_even_when_fallback_matches_other_and_latency_keeps_failures():
    _, records = run()
    formal = [row for row in records if row['stage'] == 'classification' and row['backend'] == 'chat']
    for row in formal:
        row['elapsed_ms'] = 10
    failed = next(row for row in formal if row['expected'] == '其他')
    failed.update(success=False, correct=False, error='超时', elapsed_ms=5000)
    summary = summarize(formal, 3)
    assert summary['correct'] == 5 and summary['attempts'] == 6
    assert summary['per_class']['其他']['recall'] == 2 / 3
    assert summary['latency_all']['p95_ms'] > 10
    assert summary['latency_success']['p95_ms'] == 10
    assert summary['consistency']['rate'] == .5
    report = build_report(records, {'rounds': 3}, 'completed')
    assert sum(report['paired_outcomes'].values()) == 6
    assert report['paired_outcomes']['jev_only'] == 1


def test_default_mode_never_loads_credentials_or_builds_models(monkeypatch, capsys):
    monkeypatch.setattr('app.config.load_settings', lambda: pytest.fail('离线检查不应加载密钥'))
    assert main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['questions'] == 100 and result['classification_calls'] == 600
    assert result['pipeline_pairs'] == 20


def test_existing_output_directory_rejects_calls_before_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr('app.config.load_settings', lambda: pytest.fail('已有目录不应加载密钥'))
    sentinel = tmp_path / 'old.json'
    sentinel.write_text('old report')
    with pytest.raises(SystemExit) as error:
        main(['--live', '--output-dir', str(tmp_path)])
    assert error.value.code == 2 and sentinel.read_text() == 'old report'


def test_live_pipeline_uses_separate_coreference_model(tmp_path, monkeypatch):
    from app.config import Settings
    from scripts import compare_intents as module
    from types import SimpleNamespace
    from tests.fakes import FakeChatModel

    settings = Settings(_env_file=None, llm_base_url='http://upstream.test/v1',
                        llm_api_key='test-key', llm_model='test-model',
                        embedding_api_key='test-key', jev_api_key='test-jev-key',
                        database_url='sqlite+pysqlite:///:memory:')
    chat, coreference = SimpleNamespace(max_retries=2), FakeChatModel()
    monkeypatch.setattr('app.config.load_settings', lambda: settings)
    monkeypatch.setattr('app.model.build_chat_model', lambda _: chat)
    monkeypatch.setattr('app.model.build_coreference_model', lambda _: coreference)
    monkeypatch.setattr('app.model.build_intent_model', lambda _, model: model)
    async def execute_stub(workflows, cases, tasks, emit):
        assert all(workflow.coreference_model is coreference for workflow in workflows.values())
        assert all(workflow.model is chat for workflow in workflows.values())
        return 'completed'
    monkeypatch.setattr(module, 'execute', execute_stub)
    output = tmp_path / 'report'
    assert main(['--live', '--output-dir', str(output)]) == 0
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['coreference_reasoning_effort'] == settings.llm_reasoning_effort


def test_latency_uses_median_and_interpolated_p95():
    assert latency([]) is None
    assert latency([10]) == {'n': 1, 'mean_ms': 10, 'p50_ms': 10, 'p95_ms': 10}
    result = latency([1, 2, 3, 4, 5])
    assert result['p50_ms'] == 3 and result['p95_ms'] == 4.8
