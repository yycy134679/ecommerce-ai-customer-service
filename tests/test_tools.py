from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path

import pytest
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError

from app.db.seed import seed
from app.knowledge.chunking import load_documents
from app.repositories.conversations import ensure_conversation
from app.repositories.tickets import create_ticket
from app.tools.business import (
    create_ticket_tool,
    query_faq,
    query_logistics,
    query_order,
    query_product,
)
from app.tools.registry import ToolRegistry, ToolSpec
from app.tools.executor import ToolContext, execute_calls
from tests.fakes import FakeChatModel
from tests.helpers import (
    chat,
    conversation_status,
    index_chunks,
    message_rows,
    ticket_rows,
)


def test_demo_tools_are_deterministic_and_consistent():
    first = query_order.invoke({"order_id": "1001"})
    second = query_order.invoke({"order_id": "1001"})
    assert first == second
    assert first["status"] == "已发货"
    assert first["product_name"] == "智能猫砂盆" and first["amount"] == 1739
    tracking_no = first["tracking_no"]
    assert isinstance(tracking_no, str) and tracking_no

    product = query_product.invoke({"product_id": first["product_id"]})
    assert product["name"] == first["product_name"]
    assert product == query_product.invoke({"product_name": "智能猫砂盆"}) | {"product_id": first["product_id"]}

    logistics = query_logistics.invoke({"tracking_no": tracking_no})
    assert logistics["tracking_no"] == tracking_no
    assert logistics["status"] == "已揽件"
    assert logistics["traces"]
    assert logistics["traces"][0]["description"] == "成都分拨中心 已发出"
    assert query_logistics.invoke({"tracking_no": tracking_no}) == logistics


def test_shared_demo_orders_have_consistent_shipping_states():
    first = query_order.invoke({"order_id": "1001"})
    second = query_order.invoke({"order_id": "2002"})
    assert (first["status"], first["tracking_no"]) == ("已发货", "SF213502378238")
    assert (second["status"], second["tracking_no"]) == ("待付款", None)


def test_demo_order_and_logistics_states_are_consistent():
    for order_id in map(str, range(1000, 1050)):
        order = query_order.invoke({"order_id": order_id})
        if order["status"] in {"待付款", "已付款"}:
            assert order["tracking_no"] is None
            continue
        logistics = query_logistics.invoke({"tracking_no": order["tracking_no"]})
        if order["status"] == "已签收":
            assert logistics["status"] == "已签收"
            assert "已签收" in logistics["traces"][0]["description"]
        else:
            assert order["status"] == "已发货"
            assert logistics["status"] in {"已揽件", "运输中", "派送中"}


def test_logistics_tool_only_accepts_tracking_number():
    tracking_no = query_order.invoke({"order_id": "1001"})["tracking_no"]
    parameters = convert_to_openai_tool(query_logistics)["function"]["parameters"]
    assert set(parameters["properties"]) == {"tracking_no"}
    assert "物流单号" in parameters["properties"]["tracking_no"]["description"]

    with pytest.raises(ValidationError):
        query_logistics.invoke({"order_id": "1001"})
    with pytest.raises(ValidationError):
        query_logistics.invoke({"tracking_no": "1001"})
    with pytest.raises(ValidationError):
        query_logistics.invoke({"tracking_no": tracking_no, "order_id": "1001"})


def test_legacy_tracking_numbers_are_rejected():
    for tracking_no in ("TRKc2hpcG1lbnQ6MTAwMQ", "TRKc2hpcG1lbnQ6MTAwMg", "TRKc2hpcG1lbnQ6MTAwNw"):
        with pytest.raises(ValidationError):
            query_logistics.invoke({"tracking_no": tracking_no})


def test_logistics_schema_accepts_tracking_number_for_longest_order_id():
    order = query_order.invoke({"order_id": "A" * 31 + "1"})
    tracking_no = order["tracking_no"]
    assert len(tracking_no) == 14
    assert query_logistics.invoke({"tracking_no": tracking_no})["tracking_no"] == tracking_no


def test_faq_tool_uses_vector_search_and_supports_miss(make_app):
    app = make_app(FakeChatModel(), retrieval_min_score=0.1)
    index_chunks(
        app,
        [
            {
                "category": "商品常见问题 > 退货",
                "questions": "退货政策是什么？",
                "answer": "七天内可退。",
            },
            {
                "category": "商品常见问题 > 运费",
                "questions": "运费怎么计算？",
                "answer": "满 99 元包邮。",
            },
        ],
    )
    hits = query_faq.invoke(
        {"keyword": "退货政策", "knowledge": app.state.knowledge}
    )
    assert len(hits) == 1
    assert hits[0]["answer"] == "七天内可退。"
    assert (
        query_faq.invoke(
            {"keyword": "今天天气", "knowledge": app.state.knowledge}
        )
        == []
    )


def test_create_ticket_schema_excludes_injected_fields():
    parameters = convert_to_openai_tool(create_ticket_tool)["function"]["parameters"]
    assert set(parameters["properties"]) == {"description", "ticket_type"}


def test_ticket_repository_sequence_does_not_change_conversation_status(make_app):
    app = make_app(FakeChatModel())
    ensure_conversation(app.state.database, "ticket-session")
    first = create_ticket(app.state.database, "ticket-session", "需要人工", "咨询")
    second = create_ticket(app.state.database, "ticket-session", "再次需要人工", "投诉")
    assert re.fullmatch(r"TK\d{8}000001", first["ticket_no"])
    assert re.fullmatch(r"TK\d{8}000002", second["ticket_no"])
    assert conversation_status(app, "ticket-session") == "进行中"


def test_ticket_number_uses_max_after_gap(make_app):
    app = make_app(FakeChatModel())
    ensure_conversation(app.state.database, "gap-session")
    first = create_ticket(app.state.database, "gap-session", "第一张", "咨询")
    second = create_ticket(app.state.database, "gap-session", "第二张", "咨询")
    with app.state.database.session() as session:
        from app.db.models import Ticket

        session.delete(session.get(Ticket, first["ticket_no"]))
        session.commit()
    third = create_ticket(app.state.database, "gap-session", "第三张", "咨询")
    assert third["ticket_no"].endswith("000003")
    assert second["ticket_no"].endswith("000002")


def test_seed_is_idempotent_with_replaced_knowledge_docs(make_app):
    app = make_app(FakeChatModel())
    first = seed(app.state.database)
    second = seed(app.state.database)
    assert first == second
    assert first["conversations"] == 1
    assert first["messages"] == 6
    assert "faq" not in first
    assert "faq" not in inspect(app.state.database.engine).get_table_names()
    drafts = load_documents(Path("knowledge"))
    assert any("MH-LP100" in row.section_path for row in drafts)
    assert any("退货政策" in row.questions for row in drafts)


def test_tool_turn_events_persistence_and_history(make_app):
    tracking_no = query_order.invoke({"order_id": "1001"})["tracking_no"]
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "call_logistics",
                        "name": "query_logistics",
                        "args": {"tracking_no": tracking_no},
                    }
                ]
            },
            {"text": "订单 1001 正在运输中，预计明天送达。"},
        ]
    )
    app = make_app(model)
    events = chat(app, "订单 1001 的物流到哪了")
    session_id = events[0][1]["session_id"]

    names = [name for name, _ in events]
    assert names[0] == "session"
    assert names.index("tool_start") < names.index("tool_end")
    assert names[-1] == "done"
    start = next(data for name, data in events if name == "tool_start")
    assert start["label"] == "查物流"
    assert start["args"] == {"tracking_no": tracking_no}
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is True and end["attempts"] == 1

    rows = message_rows(app, session_id)
    assert [row[0] for row in rows] == ["user", "assistant", "assistant"]
    assert rows[1][2][0]["id"] == "call_logistics"
    tool_result = next(message for message in model.seen[1] if message.type == "tool")
    assert tool_result.tool_call_id == "call_logistics"
    assert json.loads(tool_result.content)["ok"] is True

    assert len(model.bind_calls) == 2
    assert "query_logistics" in model.bind_calls[0]["names"]
    second_call_text = "\n".join(message.content for message in model.seen[1])
    assert "已揽件" in second_call_text


def test_multiple_independent_tools_run_in_request_order(make_app):
    tracking_no = query_order.invoke({"order_id": "1002"})["tracking_no"]
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {"id": "c1", "name": "query_order", "args": {"order_id": "1001"}},
                    {
                        "id": "c2",
                        "name": "query_logistics",
                        "args": {"tracking_no": tracking_no},
                    },
                    {
                        "id": "c3",
                        "name": "query_product",
                        "args": {"product_id": "P1001"},
                    },
                ]
            },
            {"text": "订单和物流都在这里。"},
        ]
    )
    app = make_app(model)
    events = chat(app, "订单 1001 的状态和物流")
    ends = [data for name, data in events if name == "tool_end"]
    assert {item["name"] for item in ends} == {
        "query_order",
        "query_logistics",
        "query_product",
    }
    assert {item["id"] for item in ends} == {"c1", "c2", "c3"}


def test_two_tools_run_concurrently(make_app):
    barrier = threading.Barrier(2, timeout=1)

    @tool("query_order")
    def slow_a(item: str) -> dict[str, str]:
        """慢工具 A。"""

        barrier.wait()
        return {"item": item}

    @tool("query_product")
    def slow_b(item: str) -> dict[str, str]:
        """慢工具 B。"""

        barrier.wait()
        return {"item": item}

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {"id": "a", "name": "query_order", "args": {"item": "a"}},
                    {"id": "b", "name": "query_product", "args": {"item": "b"}},
                ]
            },
            {"text": "两个都查完了。"},
        ]
    )
    app = make_app(model, tool_timeout_seconds=2)
    app.state.tool_registry = ToolRegistry(
        [
            ToolSpec(slow_a, "慢 A") if spec.name == "query_order" else
            ToolSpec(slow_b, "慢 B") if spec.name == "query_product" else spec
            for spec in app.state.tool_registry.specs()
        ]
    )
    events = chat(app, "同时查两个")
    ends = [data for name, data in events if name == "tool_end"]
    assert [item["ok"] for item in ends] == [True, True]
    assert events[-1][0] == "done"


def test_more_than_three_calls_are_rejected_without_breaking_turn(make_app):
    calls = [
        {"id": f"c{index}", "name": "query_order", "args": {"order_id": str(index)}}
        for index in range(4)
    ]
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": 0.95}, turns=[{"tool_calls": calls}, {"text": "查完了。"}])
    app = make_app(model)
    events = chat(app, "一次查四单")
    ends = [data for name, data in events if name == "tool_end"]
    assert len(ends) == 4
    assert next(item for item in ends if item["id"] == "c3")["ok"] is False
    assert next(item for item in ends if item["id"] == "c3")["attempts"] == 0
    assert events[-1][0] == "done"


def test_unknown_tool_returns_error_to_model(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {"tool_calls": [{"id": "c1", "name": "refund_now", "args": {}}]},
            {"text": "这项操作暂时做不了，可以帮你转人工。"},
        ]
    )
    app = make_app(model)
    events = chat(app, "直接给我退款")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False
    second_call_text = "\n".join(message.content for message in model.seen[1])
    assert "没有这个工具" in second_call_text


def test_order_id_in_logistics_args_is_rejected_before_execution(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "query_logistics",
                        "args": {"order_id": "1001"},
                    }
                ]
            },
            {"text": "请提供物流单号，我再帮你查。"},
        ]
    )
    app = make_app(model)
    events = chat(app, "查这个单号")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False
    assert end["attempts"] == 0
    second_call_text = "\n".join(message.content for message in model.seen[1])
    assert "参数不合法" in second_call_text


def test_readonly_tool_retries_after_timeout(make_app):
    calls: list[str] = []

    @tool("query_order")
    def flaky_query(item: str) -> dict[str, str]:
        """第一次很慢，之后正常返回。"""

        calls.append(item)
        if len(calls) == 1:
            time.sleep(0.2)
        return {"item": item}

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {"tool_calls": [{"id": "c1", "name": "query_order", "args": {"item": "x"}}]},
            {"text": "查到了。"},
        ]
    )
    app = make_app(
        model, tool_timeout_seconds=0.05, tool_max_retries=1
    )
    app.state.tool_registry = ToolRegistry(
        [
            ToolSpec(flaky_query, "慢查询", retryable=True)
            if spec.name == "query_order"
            else spec
            for spec in app.state.tool_registry.specs()
        ]
    )
    events = chat(app, "查一下")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is True
    assert end["attempts"] == 2
    assert len(calls) == 2


def test_non_retryable_tool_runs_once(make_app):
    calls: list[str] = []

    @tool("query_order")
    def never_retry(item: str) -> dict[str, str]:
        """总是失败。"""

        calls.append(item)
        raise RuntimeError("boom")

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {"tool_calls": [{"id": "c1", "name": "query_order", "args": {"item": "x"}}]},
            {"text": "这次没成功。"},
        ]
    )
    app = make_app(model, tool_max_retries=2)
    app.state.tool_registry = ToolRegistry(
        [
            ToolSpec(never_retry, "不重试查询", retryable=False)
            if spec.name == "query_order"
            else spec
            for spec in app.state.tool_registry.specs()
        ]
    )
    events = chat(app, "试一下")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False
    assert end["attempts"] == 1
    assert len(calls) == 1


def test_timeout_after_retries_returns_error_and_finishes_turn(make_app):
    @tool("query_order")
    def always_slow(item: str) -> dict[str, str]:
        """总是超过超时时间。"""

        time.sleep(0.2)
        return {"item": item}

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {"tool_calls": [{"id": "c1", "name": "query_order", "args": {"item": "x"}}]},
            {"text": "暂时查不到，请稍后再试。"},
        ]
    )
    app = make_app(model, tool_timeout_seconds=0.05, tool_max_retries=1)
    app.state.tool_registry = ToolRegistry(
        [
            ToolSpec(always_slow, "慢查询", retryable=True)
            if spec.name == "query_order"
            else spec
            for spec in app.state.tool_registry.specs()
        ]
    )
    events = chat(app, "查一下")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False
    assert end["attempts"] == 2
    assert events[-1][0] == "done"


def test_transient_database_error_is_retried(make_app):
    attempts: list[int] = []

    @tool("query_order")
    def db_flaky(item: str) -> dict[str, str]:
        """模拟数据库连接临时失败。"""

        attempts.append(1)
        raise OperationalError("SELECT 1", {}, Exception("connection lost"), connection_invalidated=True)

    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {"tool_calls": [{"id": "c1", "name": "query_order", "args": {"item": "x"}}]},
            {"text": "系统暂时不可用。"},
        ]
    )
    app = make_app(model, tool_max_retries=1)
    app.state.tool_registry = ToolRegistry(
        [
            ToolSpec(db_flaky, "查库存", retryable=True)
            if spec.name == "query_order"
            else spec
            for spec in app.state.tool_registry.specs()
        ]
    )
    events = chat(app, "查一下")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False
    assert end["attempts"] == 2
    assert len(attempts) == 2


def test_tool_end_is_yielded_as_each_tool_finishes(make_app):
    @tool("fast_tool")
    def fast_tool(item: str) -> dict[str, str]:
        """很快。"""

        time.sleep(0.02)
        return {"item": item}

    @tool("slow_tool")
    def slow_tool(item: str) -> dict[str, str]:
        """较慢。"""

        time.sleep(0.2)
        return {"item": item}

    app = make_app(FakeChatModel())
    registry = ToolRegistry(
        [ToolSpec(fast_tool, "快"), ToolSpec(slow_tool, "慢")]
    )
    calls = [
        {"id": "fast", "name": "fast_tool", "args": {"item": "f"}},
        {"id": "slow", "name": "slow_tool", "args": {"item": "s"}},
    ]
    context = ToolContext(app.state.database, "order-session")

    async def collect():
        order = []
        async for outcome in execute_calls(
            registry, calls, context, timeout=2, max_retries=0
        ):
            order.append(outcome.call_id)
        return order

    assert asyncio.run(collect()) == ["fast", "slow"]


def test_faq_round_hit_and_miss(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "query_faq",
                        "args": {"keyword": "退货政策"},
                    }
                ]
            },
            {"text": "签收后 7 天内可以退货。"},
            {
                "tool_calls": [
                    {"id": "c2", "name": "query_faq", "args": {"keyword": "邮费"}}
                ]
            },
            {"text": "没找到相关规定，建议转人工确认。"},
        ]
    )
    app = make_app(model, retrieval_min_score=0.1)
    index_chunks(
        app,
        [
            {
                "category": "商品常见问题 > 退货",
                "questions": "退货政策是什么？",
                "answer": "签收后 7 天内可以退货。",
            }
        ],
    )

    first = chat(app, "退货政策是什么")
    start = next(data for name, data in first if name == "tool_start")
    assert start["args"]["keyword"] == "退货政策"
    assert next(data for name, data in first if name == "tool_end")["ok"] is True

    second = chat(app, "邮费是多少")
    end = next(data for name, data in second if name == "tool_end")
    assert end["ok"] is True
    second_text = "\n".join(message.content for message in model.seen[3])
    assert '"ok": true, "data": []' in second_text


def test_create_ticket_tool_is_registered_and_requires_customer_confirmation(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "create_ticket",
                        "args": {
                            "description": "顾客要求人工处理退款",
                            "ticket_type": "仅退款",
                            "conversation_id": "forged-session",
                        },
                    }
                ]
            },
            {"text": "已为你创建工单，稍后人工客服会联系你。"},
            {"text": "没有创建工单。需要您明确要求并确认后才能提交建单。"},
        ]
    )
    app = make_app(model)
    events = chat(app, "转人工")
    session_id = events[0][1]["session_id"]
    assert events[-1][0] == "done"
    assert ticket_rows(app) == []
    assert conversation_status(app, session_id) == "进行中"
    assert all("create_ticket" in call["names"] for call in model.bind_calls)
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False


def test_create_ticket_tool_has_no_side_effect_when_agent_later_fails(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "create_ticket",
                        "args": {"description": "需要人工", "ticket_type": "咨询"},
                    }
                ]
            },
            {"fail": True},
        ]
    )
    app = make_app(model)
    events = chat(app, "转人工")
    session_id = events[0][1]["session_id"]
    assert [name for name, _ in events if not name.startswith("progress_")] == ["session", "tool_start", "tool_end", "error"]
    assert message_rows(app, session_id) == []
    assert ticket_rows(app) == []
    assert conversation_status(app, session_id) == "进行中"
