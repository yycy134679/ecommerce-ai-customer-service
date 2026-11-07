import asyncio
import io
import json
import logging
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import select

from app.agent.state import reset_turn_fields
from app.agent.workflow import (
    ExitRoute,
    WorkflowNodes,
    evaluate_evidence_gate,
    route_for_intent,
)
from app.db.models import LowConfidenceQuestion
from app.knowledge.errors import KnowledgeUnavailable
from tests.fakes import FakeChatModel
from tests.helpers import index_chunks, message_rows


def turn_state(message: str, **overrides):
    state = {
        "messages": [HumanMessage(content=message)],
        "conversation_id": "workflow-session",
        "customer_id": "guest",
        "user_message": message,
    }
    state.update(reset_turn_fields())
    state.update(overrides)
    return state


def workflow_nodes(make_app, model, knowledge=None, **kwargs):
    app = make_app(model if isinstance(model, FakeChatModel) else FakeChatModel())
    return app, WorkflowNodes(
        settings=app.state.settings,
        model=model,
        knowledge=knowledge or app.state.knowledge,
        database=app.state.database,
        **kwargs,
    )


class RecordingIntentModel:
    def __init__(self, result=None, *, error=None, delay=0):
        self.result = result
        self.error = error
        self.delay = delay
        self.messages = []

    def with_structured_output(
        self,
        schema,
        *,
        method="json_schema",
        include_raw=False,
        **kwargs,
    ):
        async def invoke(messages):
            self.messages.extend(messages)
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.error:
                raise self.error
            parsed = schema.model_validate(self.result)
            if not include_raw:
                return parsed
            return {
                "raw": AIMessage(content=""),
                "parsed": parsed,
                "parsing_error": None,
            }

        return SimpleNamespace(ainvoke=invoke)


class StaticKnowledge:
    def __init__(self, report=None, *, strategy="hybrid_rerank", error=None):
        self.report = report
        self.strategy = strategy
        self.error = error
        self.queries = []

    @property
    def score_type(self):
        return {"dense": "COSINE", "bm25": "BM25", "hybrid": "RRF", "hybrid_rerank": "Rerank"}[
            self.strategy
        ]

    def search_with_diagnostics(self, keyword, category=None):
        self.queries.append(keyword)
        if self.error:
            raise self.error
        return self.report


def candidate(item_id=11, *, eligible=True, score=0.9):
    return {
        "id": item_id,
        "score": score,
        "eligible": eligible,
        "question": "退款多久到账？",
        "answer": "退款在 1 到 3 个工作日到账。",
        "category": "退款",
        "section_path": "售后政策 > 退款",
    }


def hybrid_report(
    items=None, *, batch_eligible=True, best_score=0.9,
    out_of_scope=False, scope_reason=None,
):
    items = [candidate()] if items is None else items
    return {
        "results": items,
        "diagnostics": {
            "original_query": "退款多久到账",
            "normalized_query": "退款多久到账",
            "expanded_query": "退款多久到账",
            "rerank_query": "退款多久到账",
            "best_score": best_score,
            "batch_min_score": 0.05,
            "batch_eligible": batch_eligible,
            "candidate_min_score": 0.02,
            "out_of_scope": out_of_scope,
            "scope_reason": scope_reason,
        },
    }


def run_node(coroutine):
    return asyncio.run(coroutine)


def apply_update(state, update):
    for key, value in update.items():
        state[key] = value
    return state


def capturing_logger():
    stream = io.StringIO()
    logger = logging.getLogger(f"test.workflow.{id(stream)}")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger, stream


def test_all_eight_intents_map_to_one_of_five_fixed_routes():
    expected = {
        "物流": ExitRoute.BUSINESS_DATA,
        "订单": ExitRoute.BUSINESS_DATA,
        "商品咨询": ExitRoute.KNOWLEDGE,
        "退款退货": ExitRoute.REFUND,
        "售后": ExitRoute.REFUND,
        "投诉": ExitRoute.COMPLAINT,
        "闲聊": ExitRoute.SCRIPT_REPLY,
        "其他": ExitRoute.SCRIPT_REPLY,
    }

    assert {intent: route_for_intent(intent) for intent in expected} == expected


def test_coreference_timeout_is_independent_of_intent_timeout(make_app):
    model = RecordingIntentModel(result={"resolved_query": "我要退款", "order_id": None,
                                         "about_specific_order": True}, delay=0.02)
    app, nodes = workflow_nodes(make_app, model, intent_timeout_seconds=0.001)
    nodes.settings = app.state.settings.model_copy(update={"coreference_timeout_seconds": 0.2})
    state = turn_state("我要退款")
    resolved = asyncio.run(nodes.resolve_coreference(state))
    assert resolved["about_specific_order"] is True
    assert resolved["trace"]["coreference_status"] == "resolved"
    classified = asyncio.run(nodes.classify_intent(state))
    assert classified["trace"]["intent_status"] == "fallback"


def test_coreference_uses_structured_model_and_keeps_original_message(make_app):
    model = FakeChatModel()
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state("MH-CB101 能用矿砂吗？")
    update = asyncio.run(nodes.resolve_coreference(state))
    assert update["resolved_query"] == state["user_message"]
    assert update["trace"]["coreference_status"] == "resolved"
    assert model.structured_calls == 1


def test_coreference_uses_separate_model_without_changing_classification(make_app):
    chat = RecordingIntentModel({"intent": "退款退货", "confidence": 0.95})
    coreference = RecordingIntentModel({
        "resolved_query": "猫砂能退款吗", "order_id": None, "about_specific_order": False,
    })
    _, nodes = workflow_nodes(make_app, chat, coreference_model=coreference)
    state = turn_state("它能退款吗")

    state.update(run_node(nodes.resolve_coreference(state)))
    assert state["resolved_query"] == "猫砂能退款吗"
    assert coreference.messages and not chat.messages
    assert run_node(nodes.classify_intent(state))["intent"] == "退款退货"
    assert chat.messages
    assert nodes.understanding.model is chat


def test_multiple_product_models_require_clarification(make_app):
    model = FakeChatModel(coreference_queue=[{'resolved_query': 'MH-W40 能水洗吗', 'order_id': None,
                                               'about_specific_order': False}],
                          structured_queue=[{'intent': '商品咨询', 'confidence': .9}])
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state('它可以水洗吗？', messages=[HumanMessage(content='介绍 MH-W20 饮水机'),
        AIMessage(content='MH-W20 是饮水机'), HumanMessage(content='MH-W40 呢'),
        AIMessage(content='MH-W40 是另一款'), HumanMessage(content='它可以水洗吗？')])
    state.update(run_node(nodes.resolve_coreference(state)))
    assert state['resolved_query'] == '它可以水洗吗？'
    assert state['trace']['product_ambiguous'] is True
    state.update(run_node(nodes.classify_intent(state)))
    assert state['route'] == ExitRoute.SCRIPT_REPLY.value
    answer = nodes.script_reply(state)['final_answer']
    assert 'MH-W20' in answer and 'MH-W40' in answer and '哪一个' in answer


def test_product_recommendations_do_not_make_customer_reference_ambiguous(make_app):
    model = FakeChatModel(coreference_queue=[{'resolved_query': 'MH-W20 的滤芯能水洗吗', 'order_id': None,
                                               'about_specific_order': False}])
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state('它的滤芯能水洗吗？', messages=[
        HumanMessage(content='介绍 MH-W20 饮水机'),
        AIMessage(content='MH-W20 容量 2L。也可以对比 MH-W40 或 MH-W60。'),
        HumanMessage(content='它的滤芯能水洗吗？'),
    ])
    state.update(run_node(nodes.resolve_coreference(state)))
    assert state['resolved_query'] == 'MH-W20 的滤芯能水洗吗'
    assert state['trace']['product_ambiguous'] is False


def test_plural_product_reference_expands_every_mentioned_model(make_app):
    model = FakeChatModel(coreference_queue=[{
        'resolved_query': '它们分别多久换一次滤芯', 'order_id': None, 'about_specific_order': False,
    }])
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state('它们分别多久换一次滤芯？', messages=[
        HumanMessage(content='MH-W20 和 MH-W40 的滤芯多久换一次？'),
        AIMessage(content='MH-W20 建议 2 到 4 周，MH-W40 建议 4 周。'),
        HumanMessage(content='它们分别多久换一次滤芯？'),
    ])
    state.update(run_node(nodes.resolve_coreference(state)))
    assert state['trace']['product_ambiguous'] is False
    assert state['trace']['product_reference'] == 'plural'
    assert state['trace']['product_models'] == ['MH-W20', 'MH-W40']
    assert 'MH-W20' in state['resolved_query'] and 'MH-W40' in state['resolved_query']
    assert '它们' not in state['resolved_query']


def test_knowledge_fallback_does_not_request_a_known_model_again(make_app):
    _, nodes = workflow_nodes(make_app, FakeChatModel())
    state = turn_state('滤芯能水洗吗', resolved_query='MH-W20 滤芯能水洗吗',
                       stop_reason='knowledge_self_check')
    answer = nodes.fallback_reply(state)['final_answer']
    assert '补充商品型号' not in answer
    assert '建工单' in answer
    assert '转人工' not in answer


def test_coreference_sends_recent_context_and_preserves_order_validation(make_app):
    model = RecordingIntentModel({
        "resolved_query": "MH-W40 滤芯能水洗吗？", "order_id": None, "about_specific_order": False,
    })
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state(
        "滤芯能水洗吗？",
        messages=[HumanMessage(content="MH-W40 的滤芯怎么换？"),
                  AIMessage(content="滤芯可以更换。"), HumanMessage(content="滤芯能水洗吗？")],
    )
    update = run_node(nodes.resolve_coreference(state))
    payload = json.loads(model.messages[-1].content)
    assert payload["近期对话"] == [
        {"role": "user", "content": "MH-W40 的滤芯怎么换？"},
        {"role": "assistant", "content": "滤芯可以更换。"},
    ]
    assert update["resolved_query"] == "MH-W40 滤芯能水洗吗？"
    model.result = {"resolved_query": "订单 999 能退吗？", "order_id": "999", "about_specific_order": True}
    rejected = run_node(nodes.resolve_coreference(turn_state("它能退吗？")))
    assert rejected["resolved_query"] == "它能退吗？"
    assert rejected["order_id"] is None
    assert rejected["trace"]["order_id_rejected"] is True


def test_intent_classification_uses_current_message_and_limited_recent_turns(make_app):
    model = RecordingIntentModel({"intent": "退款退货", "confidence": 0.95})
    _, nodes = workflow_nodes(make_app, model, recent_message_limit=2)
    state = turn_state(
        "那这个呢？",
        messages=[
            HumanMessage(content="更早的问题"),
            AIMessage(content="更早的回答"),
            HumanMessage(content="买了 LY-JK2026"),
            AIMessage(content="这款支持退货。"),
            HumanMessage(content="那这个呢？"),
        ],
    )

    update = asyncio.run(nodes.classify_intent(state))

    payload = json.loads(model.messages[-1].content)
    assert payload["当前完整问题"] == "那这个呢？"
    assert payload["近期对话"] == [
        {"role": "user", "content": "买了 LY-JK2026"},
        {"role": "assistant", "content": "这款支持退货。"},
    ]
    assert update["intent"] == "退款退货"
    assert update["route"] == ExitRoute.REFUND
    assert update["trace"]["intent_status"] == "classified"


def test_intent_classification_accumulates_model_usage(make_app):
    model = FakeChatModel(
        structured_args={"intent": "闲聊", "confidence": 0.95},
        structured_usage={
            "input_tokens": 7,
            "output_tokens": 2,
            "total_tokens": 9,
        },
    )
    _, nodes = workflow_nodes(make_app, model)

    update = asyncio.run(nodes.classify_intent(turn_state("你好")))

    assert update["token_usage"] == {
        "input_tokens": 7,
        "output_tokens": 2,
        "total_tokens": 9,
    }
    assert update["trace"]["token_usage"] == update["token_usage"]


@pytest.mark.parametrize(
    "model",
    [
        FakeChatModel(structured_args={"intent": "新增出口", "confidence": 0.95}),
        FakeChatModel(structured_args={"intent": "闲聊", "confidence": 0.95, "route": "投诉"}),
        FakeChatModel(fail=True),
    ],
)
def test_invalid_intent_falls_back_to_other_with_reason(make_app, model):
    _, nodes = workflow_nodes(make_app, model)

    update = asyncio.run(nodes.classify_intent(turn_state("帮我看看这个")))

    assert update["intent"] == "其他"
    assert update["route"] == ExitRoute.SCRIPT_REPLY
    assert update["trace"]["intent_status"] == "fallback"
    assert update["trace"]["intent_error"]


def test_intent_timeout_falls_back_to_other(make_app):
    model = RecordingIntentModel({"intent": "订单", "confidence": 0.95}, delay=0.1)
    _, nodes = workflow_nodes(make_app, model, intent_timeout_seconds=0.001)

    update = asyncio.run(nodes.classify_intent(turn_state("1001 到哪了")))

    assert update["route"] == ExitRoute.SCRIPT_REPLY
    assert "超时" in update["trace"]["intent_error"]


def test_missing_route_uses_script_reply_conditional_edge(make_app):
    _, nodes = workflow_nodes(make_app, FakeChatModel())

    assert nodes.route_after_intent(turn_state("看看这个")) == ExitRoute.SCRIPT_REPLY.value
    assert (
        nodes.route_after_intent(turn_state("看看这个", route="模型新增的出口"))
        == ExitRoute.SCRIPT_REPLY.value
    )


@pytest.mark.parametrize("intent", ["商品咨询"])
def test_knowledge_intents_always_call_existing_retriever(make_app, intent):
    assert route_for_intent(intent) == ExitRoute.KNOWLEDGE
    knowledge = StaticKnowledge(hybrid_report())
    _, nodes = workflow_nodes(make_app, FakeChatModel(), knowledge=knowledge)
    state = turn_state("这款能退吗", intent=intent, route=route_for_intent(intent).value)

    update = run_node(nodes.force_knowledge_retrieval(state))

    assert knowledge.queries == ["这款能退吗"]
    assert update["trace"]["forced_rag"] is True
    assert update["trace"]["retrieval"]["strategy"] == "hybrid_rerank"


def test_hybrid_evidence_gate_requires_batch_and_one_eligible_candidate(make_app):
    knowledge = StaticKnowledge(hybrid_report())
    app, nodes = workflow_nodes(make_app, FakeChatModel(), knowledge=knowledge)
    state = turn_state(
        "退款多久到账", intent="退款退货", route=ExitRoute.KNOWLEDGE.value
    )
    apply_update(state, run_node(nodes.force_knowledge_retrieval(state)))

    update = run_node(nodes.knowledge_evidence_gate(state))

    assert update["evidence_strength"] == "strong"
    assert update["evidence"] == [
        {
            **candidate(),
            "citation": 1,
            "url": "/knowledge/chunks/11/view",
        }
    ]
    assert "[1]" in update["evidence_context"]
    assert "售后政策 > 退款" in update["evidence_context"]
    assert "退款在 1 到 3 个工作日到账。" in update["evidence_context"]
    assert update["trace"]["evidence_gate"]["passed"] is True
    assert nodes.route_after_evidence(update) == "agent"
    with app.state.database.session() as session:
        assert session.scalar(select(LowConfidenceQuestion)) is None


def test_forced_retrieval_reuses_real_knowledge_base_and_keeps_source_data(make_app):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    ids = index_chunks(
        app,
        [
            {
                "category": "退款",
                "questions": "退款多久到账？",
                "answer": "退款在 1 到 3 个工作日到账。",
                "section_path": "售后政策 > 退款",
            }
        ],
    )
    nodes = WorkflowNodes(
        settings=app.state.settings,
        model=app.state.chat_model,
        knowledge=app.state.knowledge,
        database=app.state.database,
    )
    state = turn_state(
        "退款多久到账？", intent="退款退货", route=ExitRoute.KNOWLEDGE.value
    )
    apply_update(state, run_node(nodes.force_knowledge_retrieval(state)))

    update = run_node(nodes.knowledge_evidence_gate(state))

    assert update["evidence"][0]["id"] == ids[0]
    assert update["evidence"][0]["citation"] == 1
    assert update["evidence"][0]["section_path"] == "售后政策 > 退款"
    assert update["trace"]["retrieval"]["strategy"] == "dense"
    assert update["trace"]["retrieval"]["best_score"] > 0
    assert update["trace"]["retrieval"]["candidate_scores"]
    assert update["trace"]["evidence_gate"]["criterion"].startswith("dense")


@pytest.mark.parametrize(
    "strategy,candidates,diagnostics,expected",
    [
        ("dense", [candidate(eligible=False)], {}, False),
        ("dense", [candidate(eligible=True)], {}, True),
        ("bm25", [{**candidate(score=-1.0), "eligible": False}], {}, True),
        ("hybrid", [{**candidate(score=0.0), "eligible": False}], {}, True),
        (
            "hybrid_rerank",
            [candidate(eligible=True)],
            {"batch_eligible": False, "best_score": 0.01, "batch_min_score": 0.05},
            False,
        ),
        (
            "hybrid_rerank",
            [candidate(eligible=False)],
            {"batch_eligible": True, "best_score": 0.2, "batch_min_score": 0.05},
            False,
        ),
    ],
)
def test_score_gate_uses_each_strategy_own_contract(
    strategy, candidates, diagnostics, expected
):
    decision = evaluate_evidence_gate(strategy, candidates, diagnostics)

    assert decision.passed is expected
    if strategy in {"bm25", "hybrid"}:
        assert "有检索结果即可" in decision.criterion


def test_out_of_scope_question_fails_before_score_gate():
    decision = evaluate_evidence_gate(
        "hybrid_rerank",
        [candidate(eligible=True)],
        {
            "batch_eligible": True,
            "best_score": 0.9,
            "out_of_scope": True,
            "scope_reason": "火星殖民地不属于本店售后范围",
        },
    )

    assert decision.passed is False
    assert decision.stop_reason == "knowledge_out_of_scope"
    assert "火星殖民地" in decision.reason
    assert decision.criterion == "问题主体和场景属于本店电商售后范围"


@pytest.mark.parametrize(
    "report,error,best_score,reason_fragment",
    [
        (hybrid_report(items=[]), None, None, "未召回"),
        (
            hybrid_report(batch_eligible=False, best_score=0.01),
            None,
            0.01,
            "证据闸",
        ),
        (
            hybrid_report(
                out_of_scope=True,
                scope_reason="火星殖民地不属于本店售后范围",
            ),
            None,
            0.9,
            "超出本店售后范围",
        ),
        (None, KnowledgeUnavailable("重排服务暂时不可用"), None, "检索失败"),
    ],
)
def test_weak_knowledge_never_reaches_agent_and_records_pool(
    make_app, report, error, best_score, reason_fragment
):
    knowledge = StaticKnowledge(report, error=error)
    app, nodes = workflow_nodes(make_app, FakeChatModel(), knowledge=knowledge)
    state = turn_state(
        "退款政策到底怎样",
        intent="退款退货",
        route=ExitRoute.KNOWLEDGE.value,
    )
    apply_update(state, run_node(nodes.force_knowledge_retrieval(state)))

    update = run_node(nodes.knowledge_evidence_gate(state))

    assert update["evidence"] == []
    assert update["evidence_context"] == ""
    assert update["evidence_strength"] == "weak"
    assert reason_fragment in update["trace"]["evidence_gate"]["reason"]
    assert nodes.route_after_evidence(update) == "fallback"
    with app.state.database.session() as session:
        row = session.scalar(select(LowConfidenceQuestion))
        assert row is not None
        assert row.question == "退款政策到底怎样"
        assert row.conversation_id == "workflow-session"
        assert row.entry_point == "retrieval_low_conf"
        assert reason_fragment in row.reason


def test_complaint_returns_soothing_text_and_two_actions_without_generation(make_app):
    model = RecordingIntentModel({"intent": "投诉", "confidence": 0.95})
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state("我要投诉这次售后")
    apply_update(state, run_node(nodes.classify_intent(state)))
    calls_after_classification = len(model.messages)

    update = nodes.complaint_reply(state)

    assert "抱歉" in update["final_answer"]
    assert [action["type"] for action in update["action_suggestions"]] == [
        "transfer_human",
        "create_ticket",
    ]
    assert not any(
        phrase in update["final_answer"]
        for phrase in ("已转接", "已创建工单", "工单已创建")
    )
    assert len(model.messages) == calls_after_classification
    assert update["turn_status"] == "succeeded"
    assert update["stop_reason"] == "complaint_fixed_reply"


def test_small_talk_uses_fixed_reply_and_never_calls_generation(make_app):
    model = RecordingIntentModel({"intent": "闲聊", "confidence": 0.95})
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state("你好")
    apply_update(state, run_node(nodes.classify_intent(state)))
    calls_after_classification = len(model.messages)

    update = nodes.script_reply(state)

    assert "售后客服" in update["final_answer"]
    assert update["action_suggestions"] == []
    assert len(model.messages) == calls_after_classification
    assert update["messages"][-1].content == update["final_answer"]
    assert update["stop_reason"] == "greeting_fixed_reply"


def test_fallback_uses_fixed_text_without_weak_citations(make_app):
    model = RecordingIntentModel({"intent": "退款退货", "confidence": 0.95})
    _, nodes = workflow_nodes(make_app, model)
    state = turn_state(
        "退款政策到底怎样",
        evidence=[{"citation": 1, "answer": "不该展示的弱证据"}],
        evidence_strength="weak",
        stop_reason="knowledge_low_score",
    )

    update = nodes.fallback_reply(state)

    assert "没有足够可靠" in update["final_answer"]
    assert "不该展示的弱证据" not in update["final_answer"]
    assert "[" not in update["final_answer"]
    assert "转人工" not in update["final_answer"]
    assert "建工单" not in update["final_answer"]
    assert update["action_suggestions"] == []
    assert update["evidence"] == []
    assert update["evidence_context"] == ""
    assert update["stop_reason"] == "knowledge_low_score"
    assert model.messages == []


def test_out_of_scope_fallback_does_not_ask_for_product_model(make_app):
    _, nodes = workflow_nodes(make_app, FakeChatModel())
    state = turn_state(
        "火星殖民地的退款政策是什么？",
        stop_reason="knowledge_out_of_scope",
    )

    update = nodes.fallback_reply(state)

    assert "不在本店售后范围" in update["final_answer"]
    assert "商品型号" not in update["final_answer"]
    assert "[" not in update["final_answer"]
    assert update["stop_reason"] == "knowledge_out_of_scope"


def test_trace_and_structured_log_show_forced_rag_gate_and_session(make_app):
    logger, stream = capturing_logger()
    _, nodes = workflow_nodes(make_app, FakeChatModel(), logger=logger)
    state = turn_state(
        "退款多久到账",
        intent="退款退货",
        route=ExitRoute.KNOWLEDGE.value,
        evidence_strength="strong",
        action_suggestions=[{"type": "transfer_human", "label": "转人工演示"}],
    )
    state["trace"] = {
        "forced_rag": True,
        "retrieval": {
            "strategy": "hybrid_rerank",
            "best_score": 0.91,
            "batch_min_score": 0.05,
            "batch_eligible": True,
        },
        "evidence_gate": {"passed": True, "criterion": "重排与候选门槛"},
    }

    update = run_node(nodes.trace_turn(state))

    trace = update["trace"]
    assert trace["forced_rag"] is True
    assert trace["intent"] == "退款退货"
    assert trace["route"] == ExitRoute.KNOWLEDGE.value
    assert trace["retrieval"]["strategy"] == "hybrid_rerank"
    assert trace["retrieval"]["best_score"] == 0.91
    assert trace["evidence_gate"]["passed"] is True
    assert trace["stop_reason"] is None
    assert trace["action_suggestions"][0]["type"] == "transfer_human"
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert payload["event"] == "workflow_trace"
    assert payload["conversation_id"] == "workflow-session"
    assert payload["forced_rag"] is True
    for field in (
        "intent",
        "route",
        "forced_rag",
        "retrieval_strategy",
        "retrieval_scores",
        "evidence_gate",
        "agent_steps",
        "agent_tools",
        "token_usage",
        "action_suggestions",
        "stop_reason",
    ):
        assert field in payload


def test_trace_marks_business_route_without_forced_rag(make_app):
    logger, stream = capturing_logger()
    _, nodes = workflow_nodes(make_app, FakeChatModel(), logger=logger)
    state = turn_state(
        "订单 1001 到哪了",
        intent="物流",
        route=ExitRoute.BUSINESS_DATA.value,
    )

    update = run_node(nodes.trace_turn(state))

    assert update["trace"]["forced_rag"] is False
    assert update["trace"]["route"] == ExitRoute.BUSINESS_DATA.value
    assert update["trace"]["evidence_gate"] == {"applied": False, "passed": None}
    assert json.loads(stream.getvalue().strip())["forced_rag"] is False


def test_successful_turn_writes_user_tool_and_final_message_audit(make_app):
    app, nodes = workflow_nodes(make_app, FakeChatModel())
    state = turn_state(
        "查订单 1001",
        messages=[
            HumanMessage(content="旧问题"),
            AIMessage(content="旧回答"),
            HumanMessage(content="查订单 1001"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-order",
                        "name": "query_order",
                        "args": {"order_no": "1001"},
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content='{"ok":true,"data":{"order_no":"1001"}}',
                tool_call_id="call-order",
            ),
            AIMessage(content="订单已发货。"),
        ],
        final_answer="订单已发货。",
        turn_status="succeeded",
    )

    update = run_node(nodes.audit_turn(state))

    assert message_rows(app, "workflow-session") == [
        ("user", "查订单 1001", [], None),
        (
            "assistant",
            "",
            [{"id": "call-order", "name": "query_order", "args": {"order_no": "1001"}}],
            None,
        ),
        ("assistant", "订单已发货。", [], None),
    ]
    assert update["trace"]["audit"]["written"] is True
    assert update["trace"]["audit"]["message_count"] == 3


def test_failed_turn_does_not_write_any_message_audit(make_app):
    app, nodes = workflow_nodes(make_app, FakeChatModel())
    state = turn_state(
        "这轮会失败",
        final_answer="",
        turn_status="failed",
    )

    update = run_node(nodes.audit_turn(state))

    assert message_rows(app, "workflow-session") == []
    assert update["trace"]["audit"]["written"] is False
    assert "failed" in update["trace"]["audit"]["reason"]


def test_intent_timeout_reads_settings(make_app):
    from app.agent.intent import ScopedIntentClassifier
    from app.model import build_intent_model

    model = FakeChatModel()
    app = make_app(model)
    settings = app.state.settings.model_copy(update={"intent_timeout_seconds": 12.5})
    nodes = WorkflowNodes(model=model, settings=settings, knowledge=app.state.knowledge,
                          database=app.state.database)
    assert nodes.intent_timeout_seconds == 12.5
    # 显式参数仍优先，供测试压短等待。
    assert WorkflowNodes(model=model, settings=settings, knowledge=app.state.knowledge,
                         database=app.state.database, intent_timeout_seconds=1).intent_timeout_seconds == 1
    scoped = build_intent_model(
        app.state.settings.model_copy(update={"intent_backend": "jev_scope", "jev_model": "jev-test",
                                              "intent_timeout_seconds": 7}),
        model,
    )
    assert isinstance(scoped, ScopedIntentClassifier)
    assert scoped.primary_timeout_seconds == scoped.fallback_timeout_seconds == 7
