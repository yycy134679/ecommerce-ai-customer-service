from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agent.workflow import WorkflowNodes
from scripts.evaluate_intents import (
    IntentPrediction,
    IntentSample,
    evaluate_predictions,
    load_intent_dataset,
    main,
    render_report,
    run_workflow_evaluation,
)
from tests.fakes import FakeChatModel


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluations/intents/ch05-intents.jsonl"


def sample(
    sample_id: str,
    label: str,
    text: str,
    history: tuple[dict[str, str], ...] = (),
) -> IntentSample:
    return IntentSample(
        id=sample_id,
        text=text,
        label=label,
        history=history,
        note="",
    )


def test_metrics_count_invalid_labels_and_exceptions_as_wrong() -> None:
    samples = [
        sample("one", "物流", "订单 1001 的快递到哪了？"),
        sample("two", "订单", "订单 1001 买了什么？"),
        sample("three", "投诉", "我要投诉。"),
    ]
    predictions = [
        IntentPrediction(label="物流"),
        IntentPrediction(label="退款"),
        IntentPrediction(label=None, error="RuntimeError：上游超时"),
    ]

    report = evaluate_predictions(samples, predictions)

    assert report.total == 3
    assert report.correct == 1
    assert report.accuracy == 1 / 3
    assert report.per_class["物流"]["accuracy"] == 1.0
    assert report.per_class["订单"]["accuracy"] == 0.0
    assert report.confusion["订单"]["<错误>"] == 1
    assert report.confusion["投诉"]["<错误>"] == 1
    assert [item.sample_id for item in report.errors] == ["two", "three"]
    assert report.errors[0].predicted == "<错误>"
    assert "无效标签：退款" in (report.errors[0].error or "")
    assert "RuntimeError" in (report.errors[1].error or "")


def test_workflow_evaluation_uses_production_classifier_and_recent_context(make_app) -> None:
    model = FakeChatModel(
        structured_queue=[{"intent": "物流", "confidence": 0.95}, {"intent": "退款退货", "confidence": 0.95}]
    )
    workflow = WorkflowNodes(
        settings=make_app(model).state.settings,
        model=model,
        knowledge=None,  # type: ignore[arg-type]
        database=None,  # type: ignore[arg-type]
    )
    samples = [
        sample("follow-up", "物流", "那它现在到哪了？", history=(
            {"role": "user", "content": "订单 1001 发货了吗？"},
            {"role": "assistant", "content": "订单 1001 已发货。"},
        )),
        sample("refund", "退款退货", "退款多久到账？"),
    ]

    predictions = __import__("asyncio").run(
        run_workflow_evaluation(samples, workflow)
    )

    assert [item.label for item in predictions] == ["物流", "退款退货"]
    assert len(model.structured_seen) == 4
    prompt_payload = model.structured_seen[1][-1].content
    assert "订单 1001 发货了吗" in prompt_payload
    assert "那它现在到哪了" in prompt_payload


def test_checked_in_dataset_covers_all_intents_and_ambiguous_follow_ups() -> None:
    samples = load_intent_dataset(DATASET)

    assert len(samples) >= 35
    assert {item.label for item in samples} == {
        "物流",
        "订单",
        "商品咨询",
        "退款退货",
        "售后",
        "投诉",
        "闲聊",
    }
    counts: dict[str, int] = {}
    for item in samples:
        counts[item.label] = counts.get(item.label, 0) + 1
    assert all(count >= 5 for count in counts.values())
    assert len({item.id for item in samples}) == len(samples)
    assert any(
        item.label == "投诉" and "订单 1001" in item.text and "投诉" in item.text
        for item in samples
    )
    assert any(item.history for item in samples)
    assert any(
        item.history
        and any(word in item.text for word in ("那", "它", "这单"))
        for item in samples
    )


def test_dataset_loader_rejects_unknown_gold_label(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(
            {"id": "bad", "text": "我要退款", "label": "退款", "history": []},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="未知意图标签"):
        load_intent_dataset(path)


def test_report_and_dry_run_are_explicitly_offline(tmp_path: Path, capsys) -> None:
    samples = [
        sample("one", "物流", "订单 1001 到哪了？"),
        sample("two", "闲聊", "你好"),
    ]
    report = evaluate_predictions(
        samples,
        [IntentPrediction(label="物流"), IntentPrediction(label="物流")],
    )

    rendered = render_report(report, mode="离线假模型演练")

    assert "总准确率：1/2（50.0%）" in rendered
    assert "混淆矩阵（行=标注，列=预测）" in rendered
    assert "错误样例" in rendered
    assert "不代表真实模型效果" in rendered

    path = tmp_path / "tiny.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(item, ensure_ascii=False)
            for item in [
                {
                    "id": "one",
                    "text": "订单 1001 到哪了？",
                    "label": "物流",
                    "history": [],
                },
                {
                    "id": "two",
                    "text": "你好",
                    "label": "闲聊",
                    "history": [],
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["--dataset", str(path), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "离线假模型演练" in output
    assert "不代表真实模型效果" in output


def test_ch06_dataset_and_metrics_cover_resolution_expansion_and_fallback():
    rows = load_intent_dataset(ROOT / 'evaluations/intents/ch06-intents.jsonl')
    assert {row.label for row in rows} == {'物流', '订单', '商品咨询', '退款退货', '售后', '投诉', '闲聊', '其他'}
    assert [row.label for row in rows if row.id.startswith('drift-')] == ['物流', '退款退货', '物流']
    assert any(row.preserve_original and row.resolved_forbidden for row in rows)
    assert sum(row.expand for row in rows) >= 3
    report = evaluate_predictions(
        [sample('other', '其他', '写诗'), sample('refund', '退款退货', '它能退吗')],
        [IntentPrediction(label='其他', error='分类解析失败', coreference_correct=False),
         IntentPrediction(label='退款退货', coreference_correct=True, expansion_queries=())],
    )
    assert report.json_parse_rate == .5
    assert report.other_recall == 0
    assert report.coreference_accuracy == .5
    assert report.expansion_three_rate == 0


def test_all_upstream_failures_return_nonzero_and_existing_report_blocks_calls(tmp_path, monkeypatch):
    from scripts import evaluate_intents as module
    dataset = tmp_path / 'one.jsonl'
    dataset.write_text(json.dumps({'id': 'one', 'text': '你好', 'label': '闲聊'}) + '\n')
    monkeypatch.setattr(module, '_FixedSequenceModel', lambda: FakeChatModel())
    output = tmp_path / 'report.json'
    assert main(['--dataset', str(dataset), '--dry-run', '--output', str(output)]) == 1
    report = json.loads(output.read_text())
    assert report['status'] == 'failed' and report['json_parse_rate'] == 0
    with pytest.raises(SystemExit) as error:
        main(['--dataset', str(dataset), '--live', '--output', str(output)])
    assert error.value.code == 2
    assert json.loads(output.read_text()) == report


def live_models(monkeypatch, chat, intent, coreference=None):
    from app.config import Settings
    settings = Settings(_env_file=None, llm_base_url='http://upstream.test/v1', llm_api_key='test',
                        llm_model='test', embedding_api_key='test', database_url='sqlite:///:memory:',
                        model_context_window=128000, structured_output_method='json_mode',
                        retrieval_timeout_seconds=60)
    monkeypatch.setattr('app.config.load_settings', lambda: settings)
    monkeypatch.setattr('app.model.build_chat_model', lambda settings: chat)
    monkeypatch.setattr('app.model.build_coreference_model', lambda settings: coreference if coreference is not None else chat)
    monkeypatch.setattr('app.model.build_intent_model', lambda settings, model: intent)


@pytest.mark.parametrize('response, expected_error', [
    (ConnectionError('模型连接失败'), '模型连接失败'),
    (RuntimeError('HTTP 400: Thinking mode does not support this tool_choice'), 'tool_choice'),
    ({'intent': '闲聊', 'confidence': 3}, 'confidence'),
    ({'intent': '未知类别', 'confidence': .9}, 'intent'),
])
def test_live_preflight_failure_stops_before_dataset(tmp_path, monkeypatch, capsys, response, expected_error):
    chat = FakeChatModel()
    intent = FakeChatModel(structured_queue=[response])
    live_models(monkeypatch, chat, intent)
    output = tmp_path / 'failed.json'
    assert main(['--live', '--json', '--output', str(output)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text())
    assert report['status'] == 'preflight_failed'
    assert expected_error in report['error']
    assert 'accuracy' not in report
    assert intent.structured_calls == 1
    assert not chat.structured_seen


def test_live_preflight_success_is_not_counted_in_metrics(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / 'one.jsonl'
    dataset.write_text(json.dumps({'id': 'one', 'text': '订单1001到哪了', 'label': '物流'}) + '\n')
    chat = FakeChatModel()
    coreference = FakeChatModel()
    intent = FakeChatModel(structured_queue=[
        {'intent': '闲聊', 'confidence': .99},
        {'intent': '物流', 'confidence': .95},
    ])
    live_models(monkeypatch, chat, intent, coreference)
    assert main(['--dataset', str(dataset), '--live', '--json']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['total'] == report['correct'] == 1
    assert len(report['details']) == 1
    assert intent.structured_calls == 2
    assert intent.structured_method == 'json_mode'
    assert coreference.structured_calls == 1
    assert chat.structured_calls == 0


def test_live_preflight_uses_production_timeout(monkeypatch, capsys):
    import asyncio
    from langchain_core.runnables import RunnableLambda
    from scripts import evaluate_intents as module

    cancelled = []
    class HangingModel:
        def with_structured_output(self, *args, **kwargs):
            async def run(messages):
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.append(True)
            return RunnableLambda(run)

    chat = FakeChatModel()
    live_models(monkeypatch, chat, HangingModel())
    monkeypatch.setattr(module, 'WorkflowNodes', lambda **kwargs: WorkflowNodes(
        intent_timeout_seconds=.01, **kwargs,
    ))
    assert main(['--live']) == 1
    output = capsys.readouterr().out
    assert '前置探测失败' in output and '超时' in output
    assert cancelled == [True]
    assert not chat.structured_seen


@pytest.mark.parametrize('flags', [[], ['--dry-run']])
def test_offline_commands_do_not_build_real_models(monkeypatch, flags):
    def unexpected(settings):
        raise AssertionError('离线入口不能构造真实模型')
    monkeypatch.setattr('app.model.build_chat_model', unexpected)
    monkeypatch.setattr('app.model.build_coreference_model', unexpected)
    assert main(flags) == 0
