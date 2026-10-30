from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.tools.business import (
    create_ticket_tool,
    query_logistics,
    query_order,
    query_product,
)
from scripts.bare_react_demo import format_round, run_bare_react

from tests.fakes import FakeChatModel


READ_ONLY_TOOLS = (query_order, query_product, query_logistics)


def test_order_1001_runs_order_then_logistics_and_converges():
    tracking_no = query_order.invoke({"order_id": "1001"})["tracking_no"]
    model = FakeChatModel(
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "call_order",
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                    }
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "call_logistics",
                        "name": "query_logistics",
                        "args": {"tracking_no": tracking_no},
                    }
                ]
            },
            {"text": "订单 1001 当前在成都市运输中，承运商是京东物流。"},
        ]
    )

    result = asyncio.run(
        run_bare_react(
            model=model,
            tools=READ_ONLY_TOOLS,
            question="订单 1001 的物流到哪了？",
        )
    )

    assert result.stop_reason == "no_tool_calls"
    assert result.final_answer == "订单 1001 当前在成都市运输中，承运商是京东物流。"
    assert [round_.index for round_ in result.rounds] == [1, 2, 3]
    assert [run.name for round_ in result.rounds for run in round_.tool_runs] == [
        "query_order",
        "query_logistics",
    ]
    assert [round_.continuing for round_ in result.rounds] == [True, True, False]
    assert result.rounds[0].tool_runs[0].result["tracking_no"] == tracking_no
    assert result.rounds[1].tool_runs[0].result["status"] == "已揽件"
    assert model.bind_calls == [
        {
            "names": ["query_order", "query_product", "query_logistics"],
            "tool_choice": None,
        }
    ]


def test_one_tool_call_then_final_answer_converges():
    model = FakeChatModel(
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "call_product",
                        "name": "query_product",
                        "args": {"product_id": "P1001"},
                    }
                ]
            },
            {"text": "P1001 当前有库存。"},
        ]
    )

    result = asyncio.run(
        run_bare_react(
            model=model,
            tools=READ_ONLY_TOOLS,
            question="P1001 还有货吗？",
        )
    )

    assert result.stop_reason == "no_tool_calls"
    assert result.final_answer == "P1001 当前有库存。"
    assert len(result.rounds) == 2
    assert len(result.rounds[0].tool_runs) == 1
    assert result.rounds[0].tool_runs[0].name == "query_product"
    assert result.rounds[0].continuing is True
    assert result.rounds[-1].continuing is False


def test_missing_information_follow_up_ends_without_a_tool_call():
    model = FakeChatModel(turns=[{"text": "请问要查询的订单号是多少？"}])

    result = asyncio.run(
        run_bare_react(
            model=model,
            tools=READ_ONLY_TOOLS,
            question="帮我查一下物流。",
        )
    )

    assert result.stop_reason == "no_tool_calls"
    assert result.final_answer == "请问要查询的订单号是多少？"
    assert len(result.rounds) == 1
    assert result.rounds[0].tool_runs == ()
    assert result.rounds[0].reason == "模型未调用工具，已收敛"


def test_consecutive_identical_tool_call_stops_before_executing_it_again():
    repeated_call = {
        "id": "call_order",
        "name": "query_order",
        "args": {"order_id": "1001"},
    }
    model = FakeChatModel(
        turns=[
            {"tool_calls": [repeated_call]},
            {"tool_calls": [{**repeated_call, "id": "call_order_again"}]},
        ]
    )

    result = asyncio.run(
        run_bare_react(
            model=model,
            tools=READ_ONLY_TOOLS,
            question="订单 1001 到哪了？",
        )
    )

    assert result.stop_reason == "repeated_tool_call"
    assert len(result.rounds) == 2
    assert len(model.seen) == 2
    assert result.rounds[1].tool_runs == ()
    assert result.rounds[1].continuing is False
    assert "query_order" in result.rounds[1].reason
    assert "1001" in result.rounds[1].reason


def test_step_limit_stops_with_a_clear_fallback_and_never_calls_the_model_again():
    model = FakeChatModel(
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "call_order",
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                    }
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "call_product",
                        "name": "query_product",
                        "args": {"product_id": "P1001"},
                    }
                ]
            },
            {"text": "不应该出现第三次模型调用。"},
        ]
    )

    result = asyncio.run(
        run_bare_react(
            model=model,
            tools=READ_ONLY_TOOLS,
            question="同时查订单和商品。",
            max_steps=2,
        )
    )

    assert result.stop_reason == "step_limit"
    assert len(result.rounds) == 2
    assert len(model.seen) == 2
    assert len(result.rounds[-1].tool_runs) == 1
    assert result.rounds[-1].continuing is False
    assert "上限" in result.rounds[-1].reason
    assert "2" in result.rounds[-1].reason
    assert "2 步" in result.final_answer
    assert "不应该" not in result.final_answer


def test_each_round_is_emitted_and_formatted_for_the_command_line():
    tracking_no = query_order.invoke({"order_id": "1001"})["tracking_no"]
    model = FakeChatModel(
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "call_order",
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                    }
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "call_logistics",
                        "name": "query_logistics",
                        "args": {"tracking_no": tracking_no},
                    }
                ]
            },
            {"text": "订单 1001 正在运输中。"},
        ]
    )
    emitted = []

    result = asyncio.run(
        run_bare_react(
            model=model,
            tools=READ_ONLY_TOOLS,
            question="订单 1001 的物流到哪了？",
            on_round=emitted.append,
        )
    )

    assert emitted == list(result.rounds)
    first_round = format_round(emitted[0])
    assert "[第 1 轮]" in first_round
    assert "模型输出：" in first_round
    assert "工具调用：query_order" in first_round
    assert '"order_id": "1001"' in first_round
    assert '"tracking_no":' in first_round
    assert "状态：继续" in first_round
    last_round = format_round(emitted[-1])
    assert "工具调用：无" in last_round
    assert "状态：停止（模型未调用工具，已收敛）" in last_round


@pytest.mark.parametrize("max_steps", [0, 7])
def test_max_steps_must_stay_within_the_six_step_demo_bound(max_steps):
    with pytest.raises(ValueError, match="1 到 6"):
        asyncio.run(
            run_bare_react(
                model=FakeChatModel(),
                tools=READ_ONLY_TOOLS,
                question="你好",
                max_steps=max_steps,
            )
        )


def test_loop_refuses_to_bind_a_write_tool():
    with pytest.raises(ValueError, match="只读工具"):
        asyncio.run(
            run_bare_react(
                model=FakeChatModel(),
                tools=(*READ_ONLY_TOOLS, create_ticket_tool),
                question="帮我建工单。",
            )
        )


def test_production_code_does_not_import_the_bare_react_demo():
    app_root = Path(__file__).resolve().parents[1] / "app"
    offenders = [
        path
        for path in app_root.rglob("*.py")
        if "bare_react_demo" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []

