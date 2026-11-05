"""第六章通过运行时、SSE 和动作端点验证完整外部行为。"""
import asyncio
import json
from contextlib import aclosing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from sqlalchemy import select

from app.agent.runtime import NoPendingOrderSelection
from app.model import build_chat_model
from app.db.models import LowConfidenceQuestion, Ticket
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.chunking import parse_document
from app.tools.business import list_customer_orders
from tests.fakes import FakeChatModel
from tests.helpers import message_rows, parse_sse


class PolicyKnowledge:
    strategy = "hybrid_rerank"
    score_type = "Rerank"

    def __init__(self, *, strong=True, answer="未发货可申请退款。"):
        self.queries = []
        self.strong = strong
        self.answer = answer

    def search_multi_with_diagnostics(self, query, expanded):
        self.queries.append((query, expanded))
        return {
            "results": [{"id": 11, "score": 0.9, "eligible": True,
                         "question": "如何退款？", "answer": self.answer,
                         "category": "退款", "section_path": "退款政策"}] if self.strong else [],
            "diagnostics": {"best_score": 0.9 if self.strong else 0.01,
                            "batch_eligible": self.strong, "batch_min_score": 0.05},
        }

    def search_with_diagnostics(self, query):
        return self.search_multi_with_diagnostics(query, [])


def coref(text, order_id=None, specific=True):
    return {"resolved_query": text, "order_id": order_id, "about_specific_order": specific}


def refund_model(text="我要退款", order_id=None, *, specific=True, turns=None):
    return FakeChatModel(
        coreference_queue=[coref(text, order_id, specific)],
        structured_args={"intent": "退款退货", "confidence": 0.97},
        turns=turns if turns is not None else [
            {"tool_calls": [{"name": "suggest_actions", "args": {"actions": ["refund_form"]}, "id": "refund-action"}]},
            {"text": "这单尚未发货，可以申请退款。[1]"},
        ],
    )


def snapshot(client, app, session):
    return client.portal.call(app.state.agent_runtime.graph.aget_state,
                              {"configurable": {"thread_id": session}})


def post_chat(client, text="我要退款", session="refund"):
    response = client.post("/chat/stream", json={"message": text, "session_id": session})
    assert response.status_code == 200
    return parse_sse(response.text)


def test_refund_checks_tracking_when_payment_state_does_not_settle_shipping(make_app):
    model = refund_model("订单1001能退吗", "1001", turns=[{"text": "可以先查看退款政策。[1]"}])
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        events = post_chat(client, "订单1001能退吗")
        state = snapshot(client, app, "refund").values
    calls = [data["name"] for name, data in events if name == "tool_start"]
    assert calls[:2] == ["query_order", "query_logistics"]
    assert state["order_data"]["logistics"]["tracking_no"] == state["order_data"]["tracking_no"]
    assert state["trace"]["refund_logistics_fetch"] == "success"


def test_refund_continues_when_tracking_tool_is_unavailable(make_app):
    model = refund_model("订单1001能退吗", "1001", turns=[{"text": "可以先查看退款政策。[1]"}])
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    async def discover():
        return []
    app.state.tool_registry.discover = discover
    with TestClient(app) as client:
        events = post_chat(client, "订单1001能退吗")
        state = snapshot(client, app, "refund").values
    assert any(name == "token" for name, _ in events)
    assert state["trace"]["refund_logistics_fetch"] == "unavailable"
    assert "logistics" not in state["order_data"]


def test_selector_pauses_then_resumes_original_turn_and_creates_refund(make_app):
    model = refund_model()
    app = make_app(model)
    knowledge = PolicyKnowledge()
    app.state.knowledge = knowledge
    with TestClient(app) as client:
        events = post_chat(client)
        assert [name for name, _ in events] == ["session", "interrupt"]
        cards = events[-1][1]["orders"]
        assert 4 <= len(cards) <= 6
        assert {card["order_id"] for card in cards} >= {"1001", "2002"}
        assert all(set(card) == {"order_id", "product_name", "sku", "amount", "status"} for card in cards)
        assert message_rows(app, "refund") == []
        assert snapshot(client, app, "refund").next == ("fetch_order",)
        chosen = cards[0]
        response = client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen["order_id"]})
        assert response.status_code == 200
        events = parse_sse(response.text)
        names = [name for name, _ in events]
        assert names[-2:] == ["actions", "done"]
        assert names.index("sources") < names.index("token")
        assert sum(name == "tool_start" and data["name"] == "query_order" for name, data in events) == 1
        action = next(data["items"] for name, data in events if name == "actions")
        assert action == [{"type": "refund_form", "order_id": chosen["order_id"]}]
        state = snapshot(client, app, "refund")
        assert not state.next
        assert state.values["trace"]["order_fetch"] == "selected"
        assert state.values["trace"]["audit"]["written"]
        assert state.values["expanded_queries"] == ["退款办理条件", "退货退款流程", "售后申请政策"]
        expanded = next(expanded for _, expanded in knowledge.queries
                        if "如何申请退款及已发货订单拒收退款流程" in expanded)
        assert expanded[-2:] == [
            "如何申请退款及已发货订单拒收退款流程",
            "退货退款适用范围与签收起算条件",
        ]
        rows = message_rows(app, "refund")
        assert rows[0][:2] == ("user", "我要退款")
        assert not any(role == "tool" for role, _, _, _ in rows)
        assert any(call["name"] == "query_order" for _, _, calls, _ in rows for call in calls)
        assert set(model.bind_calls[0]["names"]) == {"query_logistics", "suggest_actions", "query_promotions"}
        assert len(model.structured_seen) == 3  # 恢复不重跑指代消解、分类。
        deepseek = build_chat_model(app.state.settings.model_copy(update={
            "llm_base_url": "https://api.deepseek.com/v1", "llm_model": "deepseek-flash",
            "llm_reasoning_effort": "medium",
        }))
        payload = deepseek._get_request_payload(model.seen[0], tools=[{"type": "function", "function": {"name": "query_logistics"}}])
        assert all(message["role"] != "assistant" for message in payload["messages"])
        assert chosen["order_id"] in json.dumps(payload["messages"], ensure_ascii=False)
        assert "系统查询结果" in json.dumps(payload["messages"], ensure_ascii=False)
        ticket = client.post("/api/actions/create-refund", json={
            "session_id": "refund", "order_id": chosen["order_id"], "reason": "不想要了（七天无理由）",
            "description": "暂时不需要了",
        })
        assert ticket.status_code == 200
        with app.state.database.session() as db:
            row = db.get(Ticket, ticket.json()["ticket_no"])
            assert row.order_id == chosen["order_id"]
            assert row.ticket_type == "退货退款"
            assert "不想要了（七天无理由）" in row.description and "暂时不需要了" in row.description
        assert client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen["order_id"]}).status_code == 409


def test_refund_preparation_uses_form_knowledge_and_selected_order_in_selfcheck(make_app):
    question = "我想申请退款，需要准备哪些信息？"
    draft = parse_document(Path("tests/fixtures/mewhelp-refund-form.md"))[0]
    model = refund_model(question, turns=[
        {"text": "订单号已自动填写，请选择退款原因，补充说明可选。[1]"},
    ])
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "complete", "reason": "退款表单信息齐全", "missing": [], "source_ids": []},
    ]
    app = make_app(model, evidence_selfcheck=True)

    class FormKnowledge(PolicyKnowledge):
        def search_multi_with_diagnostics(self, query, expanded):
            report = super().search_multi_with_diagnostics(query, expanded)
            report["results"][0].update(question=draft.questions, answer=draft.answer,
                                        category=draft.category, section_path=draft.section_path)
            return report

    app.state.knowledge = FormKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client, question)
        chosen = paused[-1][1]["orders"][0]
        response = client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen["order_id"]})
        events = parse_sse(response.text)
        state = snapshot(client, app, "refund").values

    check = json.loads(model.structured_seen[-1][-1].content)
    assert check["order_data"]["order_id"] == chosen["order_id"]
    assert "退款原因" in check["sources"][0]["answer"]
    assert "补充说明" in check["sources"][0]["answer"]
    assert state["trace"]["evidence_gate"]["passed"]
    assert "订单号已自动填写" in "".join(data["content"] for name, data in events if name == "token")
    assert any(name == "sources" for name, _ in events)
    assert not any(name == "actions" for name, _ in events)


def test_refund_selfcheck_rejection_prompts_for_aftersales_details(make_app):
    model = refund_model()
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "insufficient", "reason": "缺少退款条件", "missing": ["knowledge"], "source_ids": []},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        response = client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen})
        events = parse_sse(response.text)
    answer = "".join(data["content"] for name, data in events if name == "token")
    assert "退款或售后的具体情况" in answer
    assert "商品型号" not in answer
    assert not any(name in {"sources", "actions"} for name, _ in events)


def test_extra_refund_points_without_compensation_policy_are_refused(make_app):
    question = "退货后可以额外补偿多少积分？"
    model = refund_model(question, specific=False, turns=[])
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "insufficient", "reason": "只有退款扣回积分，缺少额外补偿规则",
         "missing": ["knowledge"], "source_ids": []},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        events = post_chat(client, question)
    answer = "".join(data["content"] for name, data in events if name == "token")
    assert "无法确认" in answer
    assert not any(name in {"sources", "actions", "interrupt"} for name, _ in events)
    assert not model.bind_calls
    with app.state.database.session() as db:
        row = db.scalar(select(LowConfidenceQuestion))
        assert row.question == question
        assert row.entry_point == "self_check"
        assert row.retrieved_chunks


def test_exchange_with_mismatched_product_explains_policy_and_asks_to_confirm(make_app):
    question = "我买的卫衣小了，想换大一码，需要怎么操作？"
    draft = next(item for item in parse_document(Path("knowledge/product-faq.md"))
                 if item.questions == "换货流程怎么走")
    model = refund_model(question, turns=[{
        "text": "收到商品 7 天内可申请换货，联系客服登记后寄回商品。[1]"
                "你说的是卫衣，但选中的订单商品不同，请确认是否选对订单。"
    }])
    model.structured_queue = [
        {"intent": "售后", "confidence": 0.95},
        {"outcome": "partial", "reason": "通用换货流程有依据，商品不一致需确认", "missing": ["customer"], "source_ids": [11]},
    ]
    app = make_app(model, evidence_selfcheck=True)

    class ExchangeKnowledge(PolicyKnowledge):
        def search_multi_with_diagnostics(self, query, expanded):
            report = super().search_multi_with_diagnostics(query, expanded)
            report["results"][0].update(question=draft.questions, answer=draft.answer,
                                        category=draft.category, section_path=draft.section_path)
            return report

    app.state.knowledge = ExchangeKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client, question)
        chosen = next(card for card in paused[-1][1]["orders"] if "卫衣" not in card["product_name"])
        response = client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen["order_id"]})
        events = parse_sse(response.text)
        state = snapshot(client, app, "refund").values

    check_prompt = model.structured_seen[-1][0].content
    agent_prompt = "\n".join(str(message.content) for message in model.seen[-1])
    answer = "".join(data["content"] for name, data in events if name == "token")
    assert "订单与顾客描述不一致" in check_prompt
    assert "通用政策" in check_prompt
    assert "确认" in agent_prompt and "不一致" in agent_prompt
    assert state["trace"]["evidence_gate"]["passed"]
    assert "联系客服登记" in answer and "确认是否选对订单" in answer
    assert any(name == "sources" for name, _ in events)
    assert not any(name == "actions" for name, _ in events)


@pytest.mark.parametrize("result,expected,pooled", [
    ({"outcome": "partial", "reason": "缺知识", "missing": ["knowledge"], "source_ids": [11]}, "partial", True),
    ({"outcome": "partial", "reason": "待确认", "missing": ["customer"], "source_ids": [999]}, "error", False),
    ({"outcome": "partial", "reason": "待确认", "missing": ["customer"], "source_ids": []}, "error", False),
    ({"outcome": "invalid", "reason": "格式错误", "missing": [], "source_ids": []}, "error", False),
    (TimeoutError(), "error", False),
])
def test_selfcheck_partial_and_failure_records(make_app, result, expected, pooled):
    model = refund_model(turns=[{"text": "请按退款政策办理。[1]"}])
    model.structured_queue = [{"intent": "退款退货", "confidence": 0.97}, result]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        events = parse_sse(client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen}).text)
        state = snapshot(client, app, "refund").values
    assert state["trace"]["evidence_gate"]["self_check"]["outcome"] == expected
    with app.state.database.session() as db:
        assert bool(db.scalar(select(LowConfidenceQuestion))) is pooled
    if expected == "error":
        assert "请稍后重试" in "".join(data["content"] for name, data in events if name == "token")
        assert not any(name in {"sources", "actions"} for name, _ in events)


def test_partial_with_unconfirmed_order_suppresses_refund_action(make_app):
    model = refund_model()
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "partial", "reason": "待确认订单", "missing": ["customer"], "source_ids": [11]},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        events = parse_sse(client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen}).text)
    assert not any(name == "actions" for name, _ in events)


@pytest.mark.parametrize('outcome,passes', [('partial', True), ('complete', False), ('insufficient', False)])
def test_low_combined_confidence_only_allows_verified_partial_answer(make_app, outcome, passes):
    model = refund_model('订单1001能退吗', '1001', turns=[{'text': '未发货可申请退款。[1]'}])
    model.structured_queue = [
        {'intent': '退款退货', 'confidence': .97},
        {'outcome': outcome, 'reason': '政策仅覆盖部分情况',
         'missing': ['knowledge'] if outcome == 'partial' else [], 'source_ids': [11],
         'refund_eligibility_confirmed': True, 'eligibility_source_id': 11,
         'eligibility_quote': '未发货可申请退款。'},
    ]
    app = make_app(model, evidence_selfcheck=True, evidence_confidence_threshold=.99)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        events = post_chat(client, '订单1001能退吗')
        state = snapshot(client, app, 'refund').values
    gate = state['trace']['evidence_gate']
    assert gate['passed'] is passes
    assert gate['self_check']['partial_probe'] is True
    assert gate['self_check']['refund_eligibility_confirmed'] is False
    assert not any(name == 'actions' for name, _ in events)


@pytest.mark.parametrize("eligible", [True, False])
def test_refund_action_requires_confirmed_eligibility_when_selfcheck_enabled(make_app, eligible):
    question = "订单9995昨天收到，商品完好，不影响二次销售，普通商品，不是猫砂，也不是消耗品，页面没有标注不支持无理由退货，能退吗"
    model = refund_model(question, "9995", turns=[
        {"tool_calls": [{"name": "suggest_actions", "args": {"actions": ["refund_form"]}, "id": "refund-action"}]},
        {"text": "已签收且条件满足时可以申请退款。[1]"},
    ])
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "complete", "reason": "政策与订单条件齐全", "missing": [], "source_ids": [11],
         "refund_eligibility_confirmed": eligible, "eligibility_source_id": 11,
         "eligibility_quote": "自签收之日起 7 天内"},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge(answer=(
        "自签收之日起 7 天内，商品完好且不影响二次销售可以申请退款；"
        "定制类、生鲜类商品除外；猫砂等消耗品不支持退货。"
    ))
    with TestClient(app) as client:
        state = client.portal.call(
            lambda: app.state.agent_runtime.run_turn("refund", question, customer_id="b")
        )
    assert bool(state["action_suggestions"]) is eligible
    assert model.bind_calls[0]["tool_choice"] is None
    feedback = next(json.loads(message.content)["data"]
                    for message in model.seen[-1]
                    if isinstance(message, ToolMessage) and message.tool_call_id == "refund-action")
    assert ("refund_form" in feedback["actions"]) is eligible
    if not eligible:
        assert "未确认" in feedback["message"]


def test_refund_action_is_exposed_when_selfcheck_disabled(make_app):
    question = "订单1001能退吗"
    model = refund_model(question, "1001")
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, "refund", question)
    assert state["action_suggestions"] == [
        {"type": "refund_form", "label": "申请退款", "order_id": "1001"}
    ]
    feedback = next(json.loads(message.content)["data"]
                    for message in model.seen[-1]
                    if isinstance(message, ToolMessage) and message.tool_call_id == "refund-action")
    assert feedback["accepted"] is True and feedback["actions"] == ["refund_form"]


def test_eligibility_without_verifiable_policy_does_not_open_refund_form(make_app):
    model = refund_model()
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "complete", "reason": "只有申请流程", "missing": [], "source_ids": [],
         "refund_eligibility_confirmed": True, "eligibility_source_id": 999,
         "eligibility_quote": "未发货可申请退款。"},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        events = parse_sse(client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen}).text)
    assert not any(name == "actions" and any(item["type"] == "refund_form" for item in data["items"])
                   for name, data in events)


def test_order_cancellation_is_not_accepted_as_refund_eligibility(make_app):
    model = refund_model("订单2002能退吗", "2002", turns=[
        {"tool_calls": [{"name": "suggest_actions", "args": {"actions": ["refund_form"]}, "id": "refund-action"}]},
        {"text": "订单未发货，可以先取消订单。[1]"},
    ])
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "complete", "reason": "有办理入口", "missing": [], "source_ids": [11],
         "refund_eligibility_confirmed": True, "eligibility_source_id": 11,
         "eligibility_quote": "订单未发货前可自助取消。"},
    ]
    model.refund_review_queue = [
        {"unsupported": [{"quote": "本笔订单符合退款资格。", "reason": "取消订单不等于退款资格"}]},
    ]
    class CancellationKnowledge(PolicyKnowledge):
        def search_multi_with_diagnostics(self, query, expanded):
            result = super().search_multi_with_diagnostics(query, expanded)
            result["results"][0]["answer"] = "订单未发货前可自助取消。"
            return result
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = CancellationKnowledge()
    with TestClient(app) as client:
        events = post_chat(client, "订单2002能退吗")
        state = snapshot(client, app, "refund").values
    assert not any(name == "actions" for name, _ in events)
    assert not state["trace"]["evidence_gate"]["self_check"]["refund_eligibility_confirmed"]
    assert len(model.refund_review_seen) == 1
    assert state["final_answer"] == "订单未发货，可以先取消订单。[1]"


def test_partial_exposes_only_selected_evidence(make_app):
    class TwoSources(PolicyKnowledge):
        def search_multi_with_diagnostics(self, query, expanded):
            report = super().search_multi_with_diagnostics(query, expanded)
            report["results"].append({**report["results"][0], "id": 12, "answer": "另一条知识"})
            return report

    model = refund_model(turns=[{"text": "请按退款政策办理。[1]"}])
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "partial", "reason": "需要确认", "missing": ["customer"], "source_ids": [11]},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = TwoSources()
    with TestClient(app) as client:
        paused = post_chat(client)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        events = parse_sse(client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen}).text)
    sources = next(data for name, data in events if name == "sources")
    assert [source["id"] for source in sources["sources"]] == [11]


@pytest.mark.parametrize("tool_name", ["query_return_status", "query_warranty", "query_exchange_options"])
@pytest.mark.parametrize("outcome", ["complete", "partial"])
def test_refund_binds_and_executes_dynamically_discovered_tools(make_app, tool_name, outcome):
    from app.tools.registry import ToolSpec

    calls = []

    @tool(tool_name)
    def query_return_status(order_id: str) -> str:
        """查询退货进度。"""
        calls.append(order_id)
        return "等待寄回"

    question = "请查一下这笔订单的售后信息"
    model = refund_model(question, turns=[
        {"tool_calls": [{"name": tool_name, "args": {"order_id": "207373"}, "id": "status"}]},
        {"text": "请确认订单，退款按政策办理。[1]"},
    ])
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": outcome, "reason": "查询所需信息", "missing": ["customer"] if outcome == "partial" else [],
         "source_ids": [11], "order_confirmation_required": True},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()

    async def discover():
        return [ToolSpec(query_return_status, "查退货进度", source="mcp", mcp_server="aftersales")]

    app.state.tool_registry.discover = discover
    with TestClient(app) as client:
        paused = post_chat(client, question)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        events = parse_sse(client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen}).text)
    assert tool_name in model.bind_calls[0]["names"]
    assert all(binding["tool_choice"] is None for binding in model.bind_calls)
    assert calls == ["207373"]
    assert any(name == "tool_end" and data["name"] == tool_name and data["ok"] for name, data in events)
    assert "本轮可用工具名称" not in model.seen[0][0].content
    assert tool_name not in model.seen[0][0].content
    assert not any(name in "\n".join(str(message.content) for message in model.structured_seen[-1])
                   for name in ("query_warranty", "query_return_status", "query_exchange_options"))


def test_follow_up_after_checkpoint_delete_recovers_selected_order_from_audit(make_app):
    model = refund_model()
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client)
        chosen = paused[-1][1]["orders"][0]["order_id"]
        resumed = client.post(
            "/api/actions/resume",
            json={"session_id": "refund", "order_id": chosen},
        )
        assert parse_sse(resumed.text)[-1][0] == "done"
        client.portal.call(app.state.agent_runtime.checkpointer.adelete_thread, "refund")

        model.coreference_queue.append(coref("那单后来怎么样", chosen, True))
        model.structured_queue.append({"intent": "订单", "confidence": 0.95})
        model.turns.append({"text": "那单仍在等待退款处理。"})
        follow_up = post_chat(client, "那单后来怎么样")
        assert follow_up[-1][0] == "done"
        state = snapshot(client, app, "refund").values

    assert state["order_id"] == chosen
    assert state["trace"]["order_id_rejected"] is False
    assert all(not getattr(item, "tool_calls", []) for item in model.seen[-1])
    assert all(not isinstance(item, ToolMessage) for item in model.seen[-1])


def test_explicit_order_is_fetched_and_generic_policy_skips_selection(make_app):
    for specific in (True, False):
        question = "订单 1001 能退吗" if specific else "退货政策是什么"
        model = refund_model(question, "1001" if specific else None, specific=specific,
                             turns=[{"text": "需按退款政策办理。[1]"}])
        app = make_app(model)
        app.state.knowledge = PolicyKnowledge()
        with TestClient(app) as client:
            state = client.portal.call(app.state.agent_runtime.run_turn, "direct", question)
        assert state["turn_status"] == "succeeded"
        assert state["trace"]["order_fetch"] == ("provided" if specific else "skipped")
        assert (state["order_data"] is not None) is specific
        assert state["trace"]["forced_rag"]


@pytest.mark.parametrize("invalid_id,question", [("9999", "我要退款"), ("1001", "金额 1001 元想退款"),
                                                  ("1001", "订单 21001 想退款"), ("1001", "物流单号 TRK1001 想退款")])
def test_invented_or_unrelated_order_number_is_discarded(make_app, invalid_id, question):
    app = make_app(refund_model(question, invalid_id))
    with TestClient(app) as client:
        events = post_chat(client, question)
        assert events[-1][0] == "interrupt"
        state = snapshot(client, app, "refund").values
        assert state["order_id"] is None
        assert state["trace"]["order_id_rejected"] is True
        assert not any(name == "tool_start" for name, _ in events)


def test_nonstream_pause_survives_app_rebuild(make_app, tmp_path):
    db_url = f"sqlite+pysqlite:///{tmp_path}/shared.sqlite"
    checkpoint = str(tmp_path / "shared-checkpoint.sqlite")
    app = make_app(refund_model(), database_url=db_url, checkpoint_path=checkpoint)
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, "restart", "我要退款")
        chosen = state["interrupt"]["orders"][0]["order_id"]
        assert state["turn_status"] == "paused"
    rebuilt = make_app(refund_model(turns=[{"text": "这单可按政策申请退款。[1]"}]),
                       database_url=db_url, checkpoint_path=checkpoint)
    rebuilt.state.knowledge = PolicyKnowledge()
    with TestClient(rebuilt) as client:
        response = client.post("/api/actions/resume", json={"session_id": "restart", "order_id": chosen})
        assert parse_sse(response.text)[-1][0] == "done"
        assert message_rows(rebuilt, "restart")[0][:2] == ("user", "我要退款")


def test_new_message_abandons_selector_and_commits_original_prompt(make_app):
    model = refund_model()
    model.structured_queue = [{"intent": "退款退货", "confidence": 0.9}, {"intent": "闲聊", "confidence": 0.9}]
    app = make_app(model)
    with TestClient(app) as client:
        post_chat(client)
        events = post_chat(client, "你好")
        assert events[-1][0] == "done"
        assert [row[:2] for row in message_rows(app, "refund")][:3] == [
            ("user", "我要退款"), ("assistant", "请选择要办理的订单"), ("user", "你好"),
        ]
        assert client.post("/api/actions/resume", json={"session_id": "refund", "order_id": "1001"}).status_code == 409


def test_invalid_selection_and_resume_failure_remove_checkpoint_without_audit(make_app):
    for bad_choice in (True, False):
        app = make_app(refund_model(turns=[{"fail": True}]))
        app.state.knowledge = PolicyKnowledge()
        with TestClient(app) as client:
            events = post_chat(client)
            chosen = "notListed" if bad_choice else events[-1][1]["orders"][0]["order_id"]
            response = client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen})
            assert parse_sse(response.text)[-1][0] == "error"
            assert snapshot(client, app, "refund").metadata is None
            assert message_rows(app, "refund") == []


def test_resume_disconnect_removes_unfinished_checkpoint(make_app):
    app = make_app(refund_model())
    with TestClient(app) as client:
        events = post_chat(client)
        chosen = events[-1][1]["orders"][0]["order_id"]
        async def disconnect():
            async with aclosing(app.state.agent_runtime.resume_turn("refund", chosen)) as stream:
                assert (await anext(stream)).name == "session"
        client.portal.call(disconnect)
        assert snapshot(client, app, "refund").metadata is None
        assert message_rows(app, "refund") == []


def test_expansion_failure_uses_resolved_query_and_weak_policy_records_original(make_app):
    question = "钱咋还没回我卡里"
    model = refund_model("退款何时到账", specific=False)
    model.expansion_queue = [ValueError("扩写失败")]
    app = make_app(model)
    knowledge = PolicyKnowledge(strong=False)
    app.state.knowledge = knowledge
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, "weak", question)
        assert state["trace"]["expansion_status"] == "fallback"
        assert knowledge.queries == [("退款何时到账", [])]
        assert not state["sources"] and not state["action_suggestions"]
        with app.state.database.session() as db:
            assert db.scalars(select(LowConfidenceQuestion)).one().question == question


@pytest.mark.parametrize("decision", [{"intent": "其他", "confidence": 0.6}, {"intent": "订单", "confidence": 1.5},
                                       {"intent": "新类别", "confidence": 0.9}, {"intent": "订单"}, TimeoutError("超时")])
def test_unknown_or_failed_classification_never_enters_business_queries(make_app, decision):
    app = make_app(FakeChatModel(structured_queue=[decision]))
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, "unknown", "帮我写首诗")
    assert state["intent"] == "其他" and state["route"] == "固定话术"
    assert state["agent_steps"] == 0
    fallback = isinstance(decision, Exception) or decision.get("intent") != "其他"
    assert state["intent_confidence"] == (None if fallback else 0.6)


def test_coreference_failure_retains_original_and_classification_continues(make_app):
    model = FakeChatModel(coreference_queue=[ValueError("解析失败")], structured_args={"intent": "闲聊", "confidence": 0.8})
    app = make_app(model)
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, "coref-fail", "你好")
    assert state["resolved_query"] == "你好"
    assert state["trace"]["coreference_status"] == "fallback"
    assert state["intent"] == "闲聊"


def test_refund_endpoint_validates_reason_order_and_session(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        valid = {"session_id": "missing", "order_id": "1001", "reason": "其他"}
        assert client.post("/api/actions/create-refund", json=valid).status_code == 404
        assert client.post("/api/actions/create-refund", json={**valid, "reason": "随便"}).status_code == 422
        assert client.post("/api/actions/create-refund", json={**valid, "order_id": "1001?"}).status_code == 422
        assert client.post("/api/actions/resume", json={"session_id": "missing", "order_id": "1001"}).status_code == 409


def test_logistics_refund_logistics_resolves_previous_tool_order(make_app):
    model = FakeChatModel(
        coreference_queue=[coref("订单 1001 到哪了", "1001"), coref("订单 1001 能退吗", "1001"), coref("订单 1001 的物流到哪了", "1001")],
        structured_queue=[{"intent": intent, "confidence": 0.95} for intent in ("物流", "退款退货", "物流")],
        turns=[{"tool_calls": [{"name": "query_order", "args": {"order_id": "1001"}, "id": "lookup"}]},
               {"text": "已发货。"}, {"text": "请按退货政策核对条件。[1]"}, {"text": "这单已发货。"}],
    )
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        states = [client.portal.call(app.state.agent_runtime.run_turn, "drift", question)
                  for question in ("订单 1001 到哪了", "它能退吗", "那物流呢")]
    assert [state["route"] for state in states] == ["业务数据类", "退款售后", "业务数据类"]
    assert states[1]["resolved_query"] == "订单 1001 能退吗"
    assert states[1]["order_id"] == "1001"
    assert states[2]["expanded_queries"] == [] and states[2]["action_suggestions"] == []


def test_refund_followup_passes_order_and_recent_dialogue_to_selfcheck(make_app):
    model = FakeChatModel(
        coreference_queue=[coref("订单 1001 到哪了", "1001"), coref("订单 1001 能退吗", "1001")],
        structured_queue=[
            {"intent": "物流", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
            {"outcome": "partial", "reason": "运输中退款规则未确认", "missing": ["knowledge"],
             "source_ids": [11], "refund_eligibility_confirmed": False},
        ],
        turns=[
            {"tool_calls": [{"name": "query_order", "args": {"order_id": "1001"}, "id": "lookup"}]},
            {"text": "订单 1001 已发货。"},
            {"text": "目前订单已发货，具体退款规则需要确认。[1]"},
        ],
    )
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        client.portal.call(app.state.agent_runtime.run_turn, "stage-context", "订单 1001 到哪了")
        state = client.portal.call(app.state.agent_runtime.run_turn, "stage-context", "它能退吗")

    request = json.loads(model.structured_seen[-1][-1].content)
    assert request["order_data"]["order_id"] == "1001"
    assert request["order_data"]["status"] == "已发货"
    assert any("订单 1001 已发货" in item["content"] for item in request["recent_dialogue"])
    assert state["trace"]["evidence_gate"]["self_check"]["outcome"] == "partial"
    assert not state["action_suggestions"]


def test_refund_followup_reuses_active_order_without_selector(make_app):
    model = FakeChatModel(
        coreference_queue=[
            coref("订单 2002 的自动饮水机漏水了，能退吗", "2002"),
            coref("那帮我退款吧", None, specific=True),
        ],
        structured_queue=[
            {"intent": "退款退货", "confidence": 0.95},
            {"outcome": "complete", "reason": "已有订单与退款政策", "missing": [], "source_ids": []},
            {"intent": "其他", "confidence": 0.6},
            {"outcome": "complete", "reason": "延续上一轮退款", "missing": [], "source_ids": []},
        ],
        turns=[
            {"text": "订单 2002 已签收，可以按退货政策申请退款。[1]"},
            {"text": "已按订单 2002 继续办理退款。"},
        ],
    )
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        first = post_chat(client, "订单 2002 的自动饮水机漏水了，能退吗", "active-order")
        assert not any(name == "interrupt" for name, _ in first)
        second = post_chat(client, "那帮我退款吧", "active-order")
        state = snapshot(client, app, "active-order").values

    assert not any(name == "interrupt" for name, _ in second)
    assert state["route"] == "退款售后"
    assert state["order_id"] == "2002"
    assert state["trace"]["refund_followup_reused_order"] == "2002"
    assert "订单 2002" in state["resolved_query"]
    assert sum(
        name == "tool_start" and data["name"] == "query_order" and data["args"]["order_id"] == "2002"
        for name, data in second
    ) == 1


def test_refund_followup_reuses_only_recent_order_without_selfcheck(make_app):
    model = FakeChatModel(
        coreference_queue=[coref("订单 2002 状态", "2002"), coref("那帮我退款吧", None, specific=True)],
        structured_queue=[{"intent": "订单", "confidence": 0.95}, {"intent": "其他", "confidence": 0.6}],
        turns=[
            {"text": "订单 2002 待付款。"},
            {"text": "已按订单 2002 继续办理退款。"},
        ],
    )
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        first = post_chat(client, "订单 2002 状态", "recent-refund")
        assert first[-1][0] == "done"
        second = post_chat(client, "那帮我退款吧", "recent-refund")
        state = snapshot(client, app, "recent-refund").values

    assert not any(name == "interrupt" for name, _ in second)
    assert state["order_id"] == "2002"
    assert state["trace"]["refund_followup_reused_order"] == "2002"


def test_general_refund_policy_question_does_not_reuse_active_order(make_app):
    model = FakeChatModel(
        coreference_queue=[
            coref("订单 2002 的自动饮水机漏水了，能退吗", "2002"),
            coref("退款多久到账", None, specific=False),
        ],
        structured_queue=[
            {"intent": "退款退货", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
        ],
        turns=[
            {"text": "订单 2002 可以按退货政策核对条件。[1]"},
            {"text": "退款一般原路退回，具体到账时间以支付渠道为准。[1]"},
        ],
    )
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        first = post_chat(client, "订单 2002 的自动饮水机漏水了，能退吗", "general-policy")
        assert first[-1][0] == "done"
        second = post_chat(client, "退款多久到账", "general-policy")
        state = snapshot(client, app, "general-policy").values

    assert state["order_id"] is None
    assert state["trace"].get("refund_followup_reused_order") is None
    assert not any(
        name == "tool_start" and data["name"] == "query_order"
        for name, data in second
    )


def test_order_selection_updates_query_and_selfcheck_source(make_app):
    model = refund_model("我要退款")
    model.structured_queue = [
        {"intent": "退款退货", "confidence": 0.97},
        {"outcome": "complete", "reason": "已选订单且有退款政策", "missing": [], "source_ids": []},
    ]
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        paused = post_chat(client, "我要退款", "selected-order")
        chosen = paused[-1][1]["orders"][0]["order_id"]
        response = client.post(
            "/api/actions/resume", json={"session_id": "selected-order", "order_id": chosen},
        )
        assert response.status_code == 200
        state = snapshot(client, app, "selected-order").values

    assert state["order_id"] == chosen
    assert f"订单 {chosen}" in state["resolved_query"]
    assert state["trace"]["order_ambiguous"] is False
    assert state["trace"]["product_ambiguous"] is False
    assert state["turn_resolution"]["order_source"] == "customer_selected"
    request = json.loads(model.structured_seen[-1][-1].content)
    assert request["order_data"]["selection_source"] == "customer_selected"
    assert "不得仅因近期对话出现多笔订单而再次要求选择" in model.structured_seen[-1][0].content


def test_ambiguous_followup_does_not_choose_between_recent_orders(make_app):
    model = FakeChatModel(
        coreference_queue=[
            coref("订单 1001 状态", "1001"),
            coref("订单 2002 状态", "2002"),
            coref("订单 2002 能退吗", "2002"),
        ],
        structured_queue=[
            {"intent": "订单", "confidence": 0.95},
            {"intent": "订单", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
        ],
        turns=[{"text": "订单 1001 已发货。"}, {"text": "订单 2002 已签收。"}],
    )
    app = make_app(model)
    with TestClient(app) as client:
        post_chat(client, "订单 1001 状态", "ambiguous")
        post_chat(client, "订单 2002 状态", "ambiguous")
        events = post_chat(client, "它能退吗", "ambiguous")
        state = snapshot(client, app, "ambiguous").values

    assert state["order_id"] is None
    assert state["trace"]["order_ambiguous"] is True
    assert events[-1][0] == "interrupt"
    assert {"1001", "2002"} <= {order["order_id"] for order in events[-1][1]["orders"]}
    assert not any(name == "tool_start" and data["name"] == "query_order" for name, data in events)


def test_typed_order_choice_after_ambiguity_binds_selected_order(make_app):
    model = FakeChatModel(
        coreference_queue=[
            coref("帮我看下订单 1001 和 2002", None, specific=False),
            coref("它能退吗", None, specific=True),
            coref("就 1001 吧", None, specific=False),
        ],
        structured_queue=[
            {"intent": "订单", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
            {"outcome": "complete", "reason": "顾客已明确选择订单", "missing": [], "source_ids": []},
        ],
        turns=[
            {"text": "订单 1001 已发货，订单 2002 待付款。"},
            {"text": "请按订单 1001 的退货政策核对条件。[1]"},
        ],
    )
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        first = post_chat(client, "帮我看下订单 1001 和 2002", "typed-choice")
        assert first[-1][0] == "done"
        second = post_chat(client, "它能退吗", "typed-choice")
        assert second[-1][0] == "interrupt"
        assert second[-1][1]["kind"] == "select_order"
        third = post_chat(client, "就 1001 吧", "typed-choice")
        state = snapshot(client, app, "typed-choice").values

    assert not any(name == "interrupt" for name, _ in third)
    assert state["order_id"] == "1001"
    assert state["resolved_query"].startswith("订单 1001：")
    assert state["trace"]["order_ambiguous"] is False
    assert state["trace"]["product_ambiguous"] is False
    request = json.loads(model.structured_seen[-1][-1].content)
    assert request["order_data"]["selection_source"] == "customer_selected"


def test_corrected_order_phrase_binds_new_order_without_selector(make_app):
    model = FakeChatModel(
        coreference_queue=[coref("订单 1001 到哪了", "1001"),
                           coref("订单 2002 查下物流", "2002")],
        structured_queue=[{"intent": "物流", "confidence": 0.95},
                          {"intent": "物流", "confidence": 0.95}],
        turns=[{"text": "订单 1001 运输中。"},
               {"text": "订单 2002 待付款，没有物流信息。"}],
    )
    app = make_app(model)
    with TestClient(app) as client:
        post_chat(client, "订单 1001 到哪了？", "correction")
        events = post_chat(client, "说错了，是订单 2002，查下物流。", "correction")
        state = snapshot(client, app, "correction").values

    assert not any(name == "interrupt" for name, _ in events), events
    assert state["order_id"] == "2002"
    assert state["order_data"]["selection_source"] == "customer_selected"


def test_selection_phrase_with_bare_order_id_binds_without_selector(make_app):
    model = FakeChatModel(
        coreference_queue=[
            coref("帮我看下订单 1001 和 2002", None, specific=False),
            coref("它能退吗", None, specific=True),
            coref("订单 1001 还能退吗", "1001", specific=True),
        ],
        structured_queue=[
            {"intent": "订单", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
            {"outcome": "complete", "reason": "顾客已明确选择订单", "missing": [], "source_ids": []},
        ],
        turns=[
            {"text": "订单 1001 已发货，订单 2002 待付款。"},
            {"text": "订单 1001 按已发货状态核对退款条件。[1]"},
        ],
    )
    app = make_app(model, evidence_selfcheck=True)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        first = post_chat(client, "帮我看下订单 1001 和 2002", "bare-selection")
        assert first[-1][0] == "done"
        second = post_chat(client, "它能退吗", "bare-selection")
        assert second[-1][0] == "interrupt"
        third = post_chat(client, "还是看 1001 吧，它还能退吗？", "bare-selection")
        state = snapshot(client, app, "bare-selection").values

    assert not any(name == "interrupt" for name, _ in third)
    assert state["order_id"] == "1001"
    assert state["order_data"]["selection_source"] == "customer_selected"


def test_multi_order_message_skips_automatic_selector(make_app):
    model = FakeChatModel(
        coreference_queue=[coref("订单 1001 到哪了？顺便看看 2002", None, specific=True)],
        structured_queue=[{"intent": "物流", "confidence": 0.95}],
        turns=[{"text": "订单 1001 运输中，订单 2002 待付款。"}],
    )
    app = make_app(model)
    with TestClient(app) as client:
        events = post_chat(client, "订单 1001 到哪了？顺便看看 2002 是什么情况。", "multi-order")
        state = snapshot(client, app, "multi-order").values

    assert not any(name == "interrupt" for name, _ in events), events
    assert state["order_id"] is None


def test_unowned_refund_order_only_shows_customer_orders(make_app):
    from app.tools.business import list_customer_orders
    owned = {str(order['order_id']) for order in list_customer_orders('guest')}
    foreign = next(str(n) for n in range(3000, 9999) if str(n) not in owned)
    app = make_app(refund_model(f'订单{foreign}能退吗', foreign))
    with TestClient(app) as client:
        events = post_chat(client, f'订单{foreign}能退吗', 'foreign-order')
    assert events[-1][0] == 'interrupt'
    assert {order['order_id'] for order in events[-1][1]['orders']} == owned
    assert not any(name == 'tool_start' and data['name'] == 'query_order' for name, data in events)


def test_refund_action_requires_state_order_and_all_model_usage_is_counted(make_app):
    model = refund_model("退货政策是什么", specific=False)
    model.structured_usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    model.coreference_usage = model.structured_usage
    model.expansion_usage = model.structured_usage
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, "usage", "退货政策是什么")
    assert state["token_usage"]["total_tokens"] == 36
    assert model.structured_calls == 3  # 分类、指代消解与扩写各一次，生成后没有额外检查。
    assert model.refund_review_seen == []
    assert state["action_suggestions"] == []
    assert list_customer_orders("a") == list_customer_orders("a")


@pytest.mark.parametrize('intent,route', [
    ('物流', '业务数据类'), ('订单', '业务数据类'), ('商品咨询', '知识类'),
    ('退款退货', '退款售后'), ('售后', '退款售后'), ('投诉', '投诉'),
    ('闲聊', '固定话术'), ('其他', '固定话术'),
])
def test_eight_intents_have_five_fixed_runtime_exits(make_app, intent, route):
    model = FakeChatModel(structured_args={"intent": intent, "confidence": 0.1}, turns=[{"text": "按当前政策处理。[1]"}])
    app = make_app(model)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, 'routes', '完整的测试问题')
    assert state['route'] == route
    assert state['intent_confidence'] == 0.1  # 种子阈值不改判。


def test_order_can_be_resolved_from_paired_tool_result_without_dialogue_identifier(make_app):
    model = FakeChatModel(
        coreference_queue=[coref('查一下我的订单', specific=False), coref('订单 1001 能退吗', '1001')],
        structured_queue=[{'intent': '订单', 'confidence': 0.95}, {'intent': '退款退货', 'confidence': 0.95}],
        turns=[{'tool_calls': [{'name': 'query_order', 'args': {'order_id': '1001'}, 'id': 'lookup'}]},
               {'text': '这单已发货。'}, {'text': '请按政策核对退货条件。[1]'}],
    )
    app = make_app(model, history_max_tokens=2000)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        client.portal.call(app.state.agent_runtime.run_turn, 'tool-history', '查一下我的订单')
        state = client.portal.call(app.state.agent_runtime.run_turn, 'tool-history', '它能退吗')
    assert state['order_id'] == '1001'
    assert state['trace']['order_id_rejected'] is False


def test_multi_query_deduplicates_chunks_and_uses_resolved_query_for_reranking(make_app):
    from tests.helpers import index_chunks
    model = refund_model('订单 2002 能退吗', '2002', turns=[{'text': '请按退款规则办理。[1]'}])
    model.expansion_queue = [{'queries': ['退款条件', '退款流程', '未发货退款']}]
    app = make_app(model)
    ids = index_chunks(app, [dict(category='退款', questions=f'退款规则{i}', answer=f'退款说明{i}') for i in range(3)])

    class Store:
        def retrieve(self, vector, text, strategy, limit=50, category=None):
            if text == '订单 2002 能退吗':
                return [(ids[0], .03), (ids[1], .02)]
            return [(ids[1], .04), (ids[2], .03)]

    class Reranker:
        def rank(self, query, documents):
            return [(index, .9 - index * .1) for index in range(len(documents))]

    class NoRewrite:
        def rewrite_with_plan(self, _):
            raise AssertionError('政策路径不允许再调用查询理解')

    app.state.knowledge = KnowledgeBase(app.state.database, Store(), app.state.embeddings,
                                       strategy='hybrid_rerank', reranker=Reranker(), understanding=NoRewrite())
    with TestClient(app) as client:
        state = client.portal.call(app.state.agent_runtime.run_turn, 'dedup', '订单 2002 能退吗')
    assert {item['id'] for item in state['evidence']} == set(ids)
    assert len(state['evidence']) == 3
    assert state['retrieval_diagnostics']['rerank_query'] == '订单 2002 能退吗\n退款条件'
    assert state['trace']['evidence_gate']['passed']


def test_two_resume_requests_serialize_and_only_one_audits(make_app):
    app = make_app(refund_model(turns=[{'text': '未发货订单可申请退款。[1]'}]))
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        chosen = post_chat(client)[-1][1]['orders'][0]['order_id']
        async def competing_resumes():
            async def drain():
                try:
                    return [event.name async for event in app.state.agent_runtime.resume_turn('refund', chosen)]
                except NoPendingOrderSelection:
                    return ['conflict']
            return await asyncio.gather(drain(), drain())
        outcomes = client.portal.call(competing_resumes)
        assert sum(items[-1] == 'done' for items in outcomes) == 1
        assert outcomes.count(['conflict']) == 1
        assert sum(row[0] == 'user' for row in message_rows(app, 'refund')) == 1
