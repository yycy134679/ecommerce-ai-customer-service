import asyncio
import json

import pytest

from app.agent.workflow import WorkflowNodes
from scripts.evaluate_original_queries import DATASET, evaluate, load_cases, main
from tests.fakes import FakeChatModel


def test_original_cases_keep_questions_history_and_expectations():
    cases = load_cases()
    assert [(c["query"], c["expected"]) for c in cases["coreference"]] == [
        ("这个能退吗", "rewrite"), ("它到哪了", "rewrite"),
        ("蓝牙耳机的保修期是多久", "passthrough"), ("退货运费谁承担", "passthrough"),
    ]
    assert cases["coreference"][0]["history"] == [
        {"role": "user", "content": "蓝牙耳机什么时候到货"},
        {"role": "assistant", "content": "预计明天送达"},
    ]
    assert [c["query"] for c in cases["expansion"]] == [
        "蓝牙耳机还能申请退货吗", "订单1001的猫粮质量问题能退款吗", "智能猫砂盆坏了怎么保修",
    ]
    assert cases["drift"][0]["query"] == "那它现在到哪了"
    assert cases["drift"][0]["expected"] == "物流"
    assert [m["content"] for m in cases["drift"][0]["history"]] == [
        "订单1001到哪了", "已发货,深圳分拨中心", "那我想退了", "好的,帮您看下退款",
    ]


def test_evaluation_uses_each_original_input_and_keeps_errors_visible(make_app):
    model = FakeChatModel(
        coreference_queue=[
            {"resolved_query": "蓝牙耳机能退吗", "order_id": None, "about_specific_order": False},
            RuntimeError("failure"),
            {"resolved_query": "蓝牙耳机的保修期是多久", "order_id": None, "about_specific_order": False},
            {"resolved_query": "退货运费谁承担", "order_id": None, "about_specific_order": False},
        ],
        expansion_queue=[{"queries": ["一", "二", "三"]}] * 3,
        structured_queue=[{"intent": "物流", "confidence": 0.9}],
    )
    workflow = WorkflowNodes(settings=make_app(model).state.settings, model=model, knowledge=None, database=None)
    result = asyncio.run(evaluate(load_cases(), workflow, "all"))
    assert result["coreference"]["passed"] == 3
    assert result["coreference"]["details"][1]["error"] == "RuntimeError"
    assert result["expansion"]["passed"] == 3
    assert result["drift"]["passed"] == 1
    prompt = json.loads(model.structured_seen[-1][-1].content)
    assert "深圳分拨中心" in json.dumps(prompt, ensure_ascii=False)


def test_offline_cli_supports_single_task_and_does_not_overwrite(tmp_path, capsys):
    output = tmp_path / "report.json"
    assert main(["--task", "expansion", "--dry-run", "--output", str(output), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["counts"] == {"expansion": 3}
    assert report["results"]["expansion"]["total"] == 3
    with pytest.raises(SystemExit):
        main(["--task", "expansion", "--output", str(output)])
    assert json.loads(output.read_text()) == report


def test_existing_intent_entry_exposes_original_cases(capsys):
    from scripts.evaluate_intents import main as intent_main
    assert intent_main(["--task", "all", "--dry-run", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["counts"] == {"coreference": 4, "expansion": 3, "drift": 1}
    assert set(report["results"]) == {"coreference", "expansion", "drift"}


def test_live_model_failure_is_reported_and_returns_nonzero(monkeypatch, capsys):
    from app.config import Settings
    from scripts.evaluate_intents import main as intent_main
    model = FakeChatModel(coreference_queue=[RuntimeError("failure")] * 4)
    settings = Settings(_env_file=None, llm_base_url='http://upstream.test/v1', llm_api_key='test',
                        llm_model='test', embedding_api_key='test', database_url='sqlite:///:memory:',
                        model_context_window=128000, structured_output_method='json_mode', retrieval_timeout_seconds=1)
    monkeypatch.setattr("app.config.load_settings", lambda: settings)
    monkeypatch.setattr("app.model.build_chat_model", lambda settings: model)
    monkeypatch.setattr("app.model.build_coreference_model", lambda settings: model)
    monkeypatch.setattr("app.model.build_intent_model", lambda settings, chat: chat)
    assert intent_main(["--task", "coreference", "--live", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)["results"]["coreference"]
    assert result["passed"] == 0
    assert all(item["error"] for item in result["details"])


def test_live_original_query_evaluation_receives_production_settings(monkeypatch, capsys):
    from app.config import Settings
    from scripts import evaluate_original_queries as module
    settings = Settings(_env_file=None, llm_base_url='http://upstream.test/v1',
                        llm_api_key='test', llm_model='test', embedding_api_key='test', database_url='sqlite+pysqlite:///:memory:',
                        coreference_timeout_seconds=29)
    model = FakeChatModel()
    monkeypatch.setattr('app.config.load_settings', lambda: settings)
    monkeypatch.setattr('app.model.build_chat_model', lambda _: model)
    monkeypatch.setattr('app.model.build_coreference_model', lambda _: model)
    monkeypatch.setattr('app.model.build_intent_model', lambda _, chat: chat)
    async def evaluate_stub(cases, workflow, task):
        assert workflow.settings is settings
        assert workflow.settings.coreference_timeout_seconds == 29
        return {'coreference': {'total': 0, 'passed': 0, 'details': []}}
    monkeypatch.setattr(module, 'evaluate', evaluate_stub)
    assert module.main(['--task', 'coreference', '--live', '--json']) == 0
    assert json.loads(capsys.readouterr().out)['mode'] == '真实模型'


def test_invalid_case_dataset_is_rejected(tmp_path):
    data = json.loads(DATASET.read_text())
    data["coreference"][0]["expected"] = "invented"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data, ensure_ascii=False))
    with pytest.raises(ValueError, match="预期"):
        load_cases(path)
