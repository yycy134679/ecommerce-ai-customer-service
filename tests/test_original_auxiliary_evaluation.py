from __future__ import annotations

import asyncio
import json

import pytest

from app.knowledge.mine import MinedBatch, MinedQA, QACategory, _extract_batch
from app.services.extraction import extract_aftersales
from app.services.summary import summary_messages
from scripts.evaluate_original_auxiliary import (
    _consult_definition_change,
    _tool_names_from_lines,
    data_check,
    evaluate_extract,
    evaluate_mining,
    evaluate_retrieval,
    evaluate_summary,
    evaluate_tools,
    load_bundle,
    main,
    parse_dialog,
)
from tests.fakes import FakeChatModel


SETTINGS = type("Settings", (), {"structured_output_method": "json_schema"})()


def test_bundle_preserves_original_samples_and_counts():
    bundle = load_bundle()

    assert (len(bundle.extract), len(bundle.mining), len(bundle.retrieval),
            len(bundle.tools), len(bundle.summary)) == (5, 2, 5, 8, 3)
    assert bundle.extract[0]["text"] == "我上周买的猫爬架,订单号 MH20260701123,到货就散架了,我要退款"
    assert bundle.extract[0]["expected"] == {"order_id": "MH20260701123", "request_type": "退款"}
    assert bundle.mining[1]["expect_empty"] is True
    assert [item["query"] for item in bundle.retrieval] == [
        "邮费是多少", "快递费怎么收", "多久能发货", "东西不想要了能退吗", "怎么开发票",
    ]
    assert bundle.tools[0]["message"] == "订单 1001 的物流到哪了"
    assert bundle.tools[1]["comparability"] == "not_comparable"
    assert bundle.tools[3]["comparability"] == "not_comparable"
    assert bundle.tools[4]["comparability"] == "not_comparable"
    assert "query_faq" in bundle.tools[1]["reason"]
    assert "query_product" in bundle.tools[4]["reason"]
    assert bundle.tools[2]["comparability"] == "not_comparable"
    assert bundle.summary[0]["dialog"].startswith("用户:你好在吗")
    assert bundle.summary[2]["previous"].startswith("用户问过订单1001")


def test_data_check_marks_known_definition_differences_without_scoring():
    payload = data_check(load_bundle())

    limitations = {(item["task"], item["sample"]) for item in payload["limitations"]}
    assert limitations == {
        ("extract", "extract-01"),
        ("tools", "tool-02"),
        ("tools", "tool-03"),
        ("tools", "tool-04"),
        ("tools", "tool-05"),
        ("tools", "tool-07"),
        ("summary", "summary-03"),
    }
    assert payload["tasks"]["tools"]["comparable"] == 3
    assert payload["tasks"]["summary"]["comparable"] == 2
    assert any("新增" in note and "咨询" in note for note in payload["notes"])


def test_extract_reuses_current_schema_and_leaves_legacy_refund_partial():
    bundle = load_bundle()
    model = FakeChatModel(structured_queue=[
        {"order_id": "MH20260701123", "request_type": "仅退款", "expected_solution": "退款"},
        {"order_id": "MH20260705888", "request_type": "换货", "expected_solution": "换成三文鱼口味"},
        {"order_id": None, "request_type": "维修", "expected_solution": "维修自动喂食器"},
        {"order_id": None, "request_type": "投诉", "expected_solution": "投诉快递员"},
        {"order_id": None, "request_type": "其他", "expected_solution": "询问保养事项"},
    ])

    async def extract(text: str):
        return await extract_aftersales(model, SETTINGS, text)

    result = asyncio.run(evaluate_extract(bundle.extract, extract))

    assert (result["passed"], result["partial"], result["failed"]) == (4, 1, 0)
    first = result["details"][0]
    assert first["status"] == "partial"
    assert first["order_id_passed"] is True
    assert first["request_type_comparable"] is False
    assert first["actual"]["request_type"] == "仅退款"
    assert result["details"][1]["status"] == "passed"


def test_consult_is_a_new_label_and_does_not_reclassify_original_other():
    bundle = load_bundle()
    model = FakeChatModel(structured_queue=[
        {"order_id": "MH20260701123", "request_type": "仅退款", "expected_solution": "退款"},
        {"order_id": "MH20260705888", "request_type": "换货", "expected_solution": "换货"},
        {"order_id": None, "request_type": "维修", "expected_solution": "维修"},
        {"order_id": None, "request_type": "投诉", "expected_solution": "投诉"},
        {"order_id": None, "request_type": "咨询", "expected_solution": "询问保养事项"},
    ])

    async def extract(text: str):
        return await extract_aftersales(model, SETTINGS, text)

    result = asyncio.run(evaluate_extract(bundle.extract, extract))
    fifth = result["details"][4]

    assert (result["passed"], result["partial"], result["failed"]) == (3, 1, 1)
    assert fifth["actual"]["request_type"] == "咨询"
    assert fifth["request_type_passed"] is False
    assert fifth["status"] == "failed"
    assert fifth["definition_change"]["kind"] == "new_consult_category"
    assert "退款" in fifth["definition_change"]["original_request_types"]
    assert "咨询" in fifth["definition_change"]["current_request_types"]
    assert "不能改算原口径通过" in fifth["definition_change"]["note"]
    assert _consult_definition_change("其他", "其他") is None


def test_mining_reuses_current_batch_extraction_and_conversation_adapter():
    bundle = load_bundle()
    model = FakeChatModel(structured_queue=[
        MinedBatch(items=[MinedQA(
            conversation_id="mining-01",
            question="运费怎么算啊",
            answer="单笔订单满99元包邮,未满收取10元运费,偏远地区另计。",
            category=QACategory.POSTAGE,
        )]),
        MinedBatch(items=[]),
    ])

    async def mine(conversation_id: str, messages: list[dict[str, str]]) -> list[str]:
        items = await _extract_batch(model, SETTINGS, [("mining.jsonl", conversation_id, messages)])
        return [item.question for item in items]

    result = asyncio.run(evaluate_mining(bundle.mining, mine))

    assert (result["passed"], result["failed"]) == (2, 0)
    assert result["details"][0]["questions"] == ["运费怎么算啊"]
    assert parse_dialog(bundle.mining[0]["conversation"])[0]["role"] == "user"


def test_retrieval_scores_only_top_hit_and_keeps_miss_visible():
    bundle = load_bundle()
    answers = {
        "邮费是多少": "单笔订单满 99 元包邮。",
        "快递费怎么收": "运费按订单金额收取。",
        "多久能发货": "一般会尽快。",
        "东西不想要了能退吗": "7 天内可申请退货。",
        "怎么开发票": "在订单页提交开票申请。",
    }

    async def search(query: str):
        return [{"question": query, "answer": answers[query], "score": 0.9}]

    result = asyncio.run(evaluate_retrieval(bundle.retrieval, search))

    assert (result["passed"], result["failed"]) == (4, 1)
    assert result["details"][2]["top_answer"] == "一般会尽快。"
    assert result["details"][2]["status"] == "failed"


def test_tools_use_original_intersection_and_skip_route_changed_cases():
    bundle = load_bundle()
    responses = {
        "订单 1001 的物流到哪了": ["query_order", "query_logistics"],
        "订单 2002 多少钱": ["query_order"],
        "今天天气怎么样": [],
    }

    async def run_turn(message: str) -> list[str]:
        return responses[message]

    result = asyncio.run(evaluate_tools(bundle.tools, run_turn))

    assert (result["passed"], result["not_comparable"], result["failed"]) == (3, 5, 0)
    assert result["details"][0]["status"] == "passed"
    assert result["details"][1]["status"] == "not_comparable"
    assert result["details"][4]["status"] == "not_comparable"
    assert result["details"][4]["observed"] == []


def test_summary_uses_production_prompt_and_marks_rollup_as_extension():
    bundle = load_bundle()
    model = FakeChatModel(turns=[
        {"text": json.dumps({"summary": "订单1001的猫爬架到货散架，顾客要求退款，手机13800138000，已备注派送前致电。"}, ensure_ascii=False)},
        {"text": json.dumps({"summary": "订单2002的猫粮已签收3天，顾客因猫不爱吃要求退款，客服已记录退款诉求。"}, ensure_ascii=False)},
        {"text": json.dumps({"summary": "订单1001的猫爬架补发立柱，3天内发出。"}, ensure_ascii=False)},
    ])

    async def summarize(previous: str, dialog: str) -> str:
        rows = [type("Row", (), {"role": item["role"], "content": item["content"], "tool_calls": []})()
                for item in parse_dialog(dialog)]
        response = await model.ainvoke(summary_messages(previous, rows))
        return response.content

    result = asyncio.run(evaluate_summary(bundle.summary, summarize))

    assert (result["passed"], result["not_comparable"], result["failed"]) == (2, 1, 0)
    third = result["details"][2]
    assert third["status"] == "not_comparable"
    assert third["extension_passed"] is True
    assert "13800138000" not in third["summary"]
    assert "13800138000" in model.seen[-1][-1].content


def test_sse_parser_collects_tool_names_and_raises_error_events():
    async def lines():
        for line in [
            "event: session", 'data: {"session_id":"s1"}', "",
            "event: tool_start", 'data: {"name":"query_order"}', "",
            "event: tool_start", 'data: {"name":"query_logistics"}', "",
            "event: done", 'data: {"turn_id":"t1"}', "",
        ]:
            yield line

    assert asyncio.run(_tool_names_from_lines(lines())) == ["query_order", "query_logistics"]

    async def error_lines():
        for line in ["event: error", 'data: {"message":"模型服务暂时不可用"}', ""]:
            yield line

    with pytest.raises(RuntimeError, match="模型服务暂时不可用"):
        asyncio.run(_tool_names_from_lines(error_lines()))


def test_offline_cli_runs_data_and_fake_modes_without_environment(capsys):
    assert main(["--json"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["mode"] == "data_check"
    assert "results" not in checked

    assert main(["--mode", "fake", "--json"]) == 0
    faked = json.loads(capsys.readouterr().out)
    assert faked["mode"] == "fake"
    assert faked["tasks"]["extract"]["partial"] == 1
    assert faked["tasks"]["retrieval"]["failed"] == 0
    assert faked["tasks"]["tools"]["not_comparable"] == 5


def test_live_mode_requires_explicit_tasks_and_output_is_not_overwritten(tmp_path):
    with pytest.raises(SystemExit):
        main(["--mode", "live"])

    output = tmp_path / "report.json"
    assert main(["--output", str(output)]) == 0
    with pytest.raises(SystemExit):
        main(["--output", str(output)])
