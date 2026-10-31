from datetime import date
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agent.refund import (
    build_refund_case, finalize_refund_case, model_refund_case, order_stage,
    prompt_refund_case,
)
from app.agent.react import _refund_action_blocked
from app.agent.workflow import (
    COMPLAINT_REPLY,
    _needs_order_logistics,
    fixed_small_talk_reply,
)
from app.knowledge.chunking import parse_document
from app.tools.business import query_order
from app.tools.ticket_request import ticket_request_state, ticket_topic_switched


def test_ticket_request_can_resume_after_switching_topics_without_silent_confirmation():
    assert ticket_request_state(False, "帮我建个工单。") is True
    assert ticket_topic_switched("另外先查一下订单 1001 的物流。", "物流") is True
    assert ticket_request_state(False, "刚才的工单是投诉物流太慢，请继续办理。") is True
    assert ticket_request_state(False, "工单的物流状态怎么样？") is False
    assert ticket_request_state(True, "不要继续办理工单") is False


def policy_source() -> dict[str, object]:
    draft = next(
        item for item in parse_document(Path("knowledge/returns-policy.md"))
        if "自签收之日起 7 天内" in item.answer
    )
    return {"id": 1, "answer": draft.answer, "section_path": draft.section_path}


def policy_exclusion_source() -> dict[str, object]:
    draft = next(
        item for item in parse_document(Path("knowledge/returns-policy.md"))
        if "不支持退货的商品" in item.section_path
    )
    return {"id": 2, "answer": draft.answer, "section_path": draft.section_path}


def quality_source() -> dict[str, object]:
    draft = next(
        item for item in parse_document(Path("knowledge/returns-policy.md"))
        if "质量问题与保修" in item.section_path
    )
    return {"id": 3, "answer": draft.answer, "section_path": draft.section_path}


def transport_source() -> dict[str, object]:
    draft = next(
        item for item in parse_document(Path("knowledge/returns-policy.md"))
        if "运输破损处理" in item.section_path
    )
    return {"id": 4, "answer": draft.answer, "section_path": draft.section_path}


def messages(text: str) -> list:
    return [HumanMessage(content=text)]


def test_unopened_does_not_prove_secondary_sale_and_correction_replaces_fact():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order, messages=messages("昨天收到，还没拆封，能退吗"),
        sources=[policy_source(), policy_exclusion_source()], question="昨天收到，还没拆封，能退吗",
        today=date(2026, 10, 30),
    )
    assert case["conditions"]["item_intact"]["status"] == "unknown"
    assert case["conditions"]["resale_unaffected"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False

    complete = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品完好，不影响二次销售，普通商品，不是猫砂，也不是消耗品，页面没有标注不支持无理由退货，能退吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，商品完好，不影响二次销售，普通商品，不是猫砂，也不是消耗品，页面没有标注不支持无理由退货，能退吗",
        today=date(2026, 10, 30),
    )
    assert complete["conditions"]["within_return_window"]["status"] == "met"
    assert complete["decision"]["allowed"] is True
    corrected = build_refund_case(
        order_id="7730", order_data=order, messages=messages("商品有划痕"),
        sources=[policy_source(), policy_exclusion_source()], question="商品有划痕", previous=complete,
        today=date(2026, 10, 30),
    )
    assert corrected["conditions"]["item_intact"]["status"] == "not_met"
    assert corrected["decision"]["allowed"] is False


def test_refund_case_keeps_policy_and_customer_sources_separate():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品完好，不影响二次销售，能退吗"),
        sources=[policy_source(), policy_exclusion_source()], question="昨天收到，商品完好，不影响二次销售，能退吗",
        today=date(2026, 10, 30),
    )
    assert case["policy_conditions"]["return_window"]["source_id"] == 1
    assert case["customer_statements"]["received"]["quote"] == "昨天收到，商品完好，不影响二次销售，能退吗"
    assert finalize_refund_case(case, model_eligibility_confirmed=False,
                                order_confirmation_required=False)["decision"]["allowed"] is False


def test_pure_greeting_and_thanks_have_fixed_replies():
    assert fixed_small_talk_reply("你好！")[1] == "greeting_fixed_reply"
    assert fixed_small_talk_reply("谢谢。")[1] == "thanks_fixed_reply"
    assert fixed_small_talk_reply("谢谢，另外我想查物流") is None


def test_complaint_fixed_reply_names_demo_transfer():
    assert "转人工演示" in COMPLAINT_REPLY


def test_litter_box_is_not_treated_as_litter_consumable():
    order = query_order.invoke({"order_id": "1001"})
    case = build_refund_case(
        order_id="1001", order_data=order,
        messages=messages("昨天收到，已经拆封，能退吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，已经拆封，能退吗", today=date(2026, 10, 30),
    )
    assert "猫砂盆" in order["product_name"]
    assert case["conditions"]["category_eligible"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False


def test_shipped_order_with_tracking_requests_current_logistics():
    order = query_order.invoke({"order_id": "1001"})
    assert order["status"] == "已发货"
    assert order["tracking_no"]
    assert _needs_order_logistics("退款退货", order) is True


def test_failed_logistics_does_not_become_an_unsigned_order():
    order = {"status": "已发货", "tracking_no": "SF213502378238"}
    assert order_stage({**order, "logistics_query": "failed"}) == "unknown"
    assert order_stage({**order, "logistics_query": "unavailable"}) == "unknown"


def test_unknown_category_asks_for_the_missing_fact_and_continues_after_customer_answer():
    order = query_order.invoke({"order_id": "7730"})
    assert "category" not in order and "no_reason_return" not in order
    first = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品完好，不影响二次销售，能退吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，商品完好，不影响二次销售，能退吗", today=date(2026, 10, 30),
    )
    assert first["conditions"]["category_eligible"]["status"] == "unknown"
    assert first["decision"]["allowed"] is False
    assert any("无理由退货例外" in reason for reason in first["decision"]["reasons"])
    follow_up = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("这是普通商品，不是猫砂，也不是消耗品，没有标注不支持无理由退货"),
        sources=[policy_source(), policy_exclusion_source()], previous=first,
        question="这是普通商品，不是猫砂，也不是消耗品，没有标注不支持无理由退货",
        today=date(2026, 10, 30),
    )
    assert follow_up["conditions"]["category_eligible"]["status"] == "met"
    assert follow_up["conditions"]["category_eligible"]["source"] == "customer"
    assert follow_up["decision"]["allowed"] is True


def test_accessories_complete_is_recorded_as_a_customer_condition():
    order = query_order.invoke({"order_id": "7730"})
    complete = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品完好，配件齐全，能换货吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，商品完好，配件齐全，能换货吗", today=date(2026, 10, 30),
    )
    assert complete["customer_statements"]["item_intact"]["status"] == "met"
    assert complete["customer_statements"]["accessories_complete"]["status"] == "met"
    missing = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("收到后少了配件，能换货吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="收到后少了配件，能换货吗", today=date(2026, 10, 30),
    )
    assert missing["customer_statements"]["accessories_complete"]["status"] == "not_met"
    incomplete = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("收到了，配件不齐全"),
        sources=[policy_source(), policy_exclusion_source()],
        question="收到了，配件不齐全", today=date(2026, 10, 30),
    )
    assert incomplete["customer_statements"]["accessories_complete"]["status"] == "not_met"


def test_category_consumable_and_mark_are_confirmed_separately():
    order = query_order.invoke({"order_id": "7730"})
    first = build_refund_case(
        order_id="7730", order_data=order, messages=messages("这是普通商品"),
        sources=[policy_source(), policy_exclusion_source()], question="这是普通商品",
        today=date(2026, 10, 30),
    )
    second = build_refund_case(
        order_id="7730", order_data=order, messages=messages("不是猫砂，也不是消耗品"),
        sources=[policy_source(), policy_exclusion_source()], previous=first,
        question="不是猫砂，也不是消耗品", today=date(2026, 10, 30),
    )
    third = build_refund_case(
        order_id="7730", order_data=order, messages=messages("页面没有标注不支持无理由退货"),
        sources=[policy_source(), policy_exclusion_source()], previous=second,
        question="页面没有标注不支持无理由退货", today=date(2026, 10, 30),
    )
    assert first["conditions"]["category_eligible"]["status"] == "unknown"
    assert second["conditions"]["category_eligible"]["status"] == "unknown"
    assert third["conditions"]["category_eligible"]["status"] == "met"


def test_explicit_no_reason_return_mark_blocks_the_refund_form():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品页面标注不支持无理由退货，商品完好，不影响二次销售，能退吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，商品页面标注不支持无理由退货，商品完好，不影响二次销售，能退吗",
        today=date(2026, 10, 30),
    )
    assert case["conditions"]["category_eligible"]["status"] == "not_met"
    assert case["decision"]["allowed"] is False


def test_customer_support_statement_preserves_source_without_inferring_category():
    order = query_order.invoke({"order_id": "7730"})
    text = "昨天收到，商品页面写着支持七天无理由退货，它是饮水机，未拆封，商品完好，没有损伤，也不影响二次销售"
    case = build_refund_case(
        order_id="7730", order_data=order, messages=messages(text),
        sources=[policy_source(), policy_exclusion_source()], question=text,
        today=date(2026, 10, 30),
    )
    statements = case["customer_statements"]
    assert statements["no_reason_mark"]["status"] == "not_met"
    assert statements["no_reason_mark"]["quote"] == text
    assert statements["return_category"]["status"] == "unknown"
    assert statements["return_category"]["quote"] is None
    assert case["conditions"]["category_eligible"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False


def test_uncertain_resale_statement_is_unknown_and_keeps_possible_wording():
    order = query_order.invoke({"order_id": "7730"})
    previous = build_refund_case(
        order_id="7730", order_data=order, messages=messages("昨天收到，商品完好，不影响二次销售"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，商品完好，不影响二次销售", today=date(2026, 10, 30),
    )
    text = "我刚才说错了，商品有损伤，可能影响二次销售"
    case = build_refund_case(
        order_id="7730", order_data=order, messages=messages(text),
        sources=[policy_source(), policy_exclusion_source()], question=text,
        previous=previous, today=date(2026, 10, 30),
    )
    assert case["customer_statements"]["item_intact"]["status"] == "not_met"
    assert case["customer_statements"]["item_intact"]["quote"] == text
    assert case["customer_statements"]["resale_unaffected"]["status"] == "unknown"
    assert case["customer_statements"]["resale_unaffected"]["quote"] == text
    assert case["conditions"]["resale_unaffected"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False


def test_refund_action_requires_confirmed_eligibility_only_when_selfcheck_enabled():
    state = {
        "route": "退款售后",
        "intent": "退款退货",
        "refund_case": None,
        "action_suggestions": [{"type": "refund_form", "label": "申请退款", "order_id": "7730"}],
        "trace": {},
    }
    assert _refund_action_blocked(state, selfcheck_enabled=False) is False
    assert _refund_action_blocked(state) is True

    eligible = {
        **state,
        "refund_case": {"decision": {"allowed": True}},
        "trace": {
            "evidence_gate": {
                "self_check": {
                    "outcome": "complete",
                    "refund_eligibility_confirmed": True,
                    "order_confirmation_required": False,
                }
            }
        },
    }
    assert _refund_action_blocked(eligible) is False
    unconfirmed = {
        **eligible,
        "trace": {
            "evidence_gate": {
                "self_check": {
                    "outcome": "complete",
                    "refund_eligibility_confirmed": False,
                    "order_confirmation_required": False,
                }
            }
        },
    }
    assert _refund_action_blocked(unconfirmed) is True


def test_quality_or_warranty_clause_does_not_prove_refund_eligibility():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品有质量问题，能退吗"),
        sources=[policy_source(), policy_exclusion_source(), quality_source()],
        question="昨天收到，商品有质量问题，能退吗", today=date(2026, 10, 30),
    )
    assert case["customer_statements"]["quality_issue"]["status"] == "met"
    assert case["policy_conditions"]["quality_rule"]["status"] == "met"
    assert case["policy_conditions"]["quality_refund"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False


def test_transport_damage_policy_does_not_apply_to_an_ordinary_quality_issue():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("昨天收到，商品有质量问题，能退吗"),
        sources=[policy_source(), policy_exclusion_source(), quality_source(), transport_source()],
        question="昨天收到，商品有质量问题，能退吗", today=date(2026, 10, 30),
    )
    assert case["decision"]["applicable_path"] == "quality"
    assert case["policy_conditions"]["transport_damage"]["status"] == "met"
    assert case["decision"]["allowed"] is False


def test_transport_damage_claim_keeps_evidence_and_verification_unconfirmed():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("运输途中破损，昨天收到，有开箱视频和照片，能退款吗"),
        sources=[policy_source(), policy_exclusion_source(), transport_source()],
        question="运输途中破损，昨天收到，有开箱视频和照片，能退款吗", today=date(2026, 10, 30),
    )
    assert case["decision"]["applicable_path"] == "transport_damage"
    assert case["conditions"]["damage_evidence"]["status"] == "met"
    assert case["conditions"]["within_transport_window"]["status"] == "met"
    assert case["conditions"]["platform_verification"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False


def test_transport_window_keeps_two_natural_days_unknown_without_a_time():
    order = query_order.invoke({"order_id": "7730"})
    two_days = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("2026-10-28收到，运输途中破损，有开箱视频和照片，能退款吗"),
        sources=[policy_source(), policy_exclusion_source(), transport_source()],
        question="2026-10-28收到，运输途中破损，有开箱视频和照片，能退款吗", today=date(2026, 10, 30),
    )
    three_days = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("2026-10-27收到，运输途中破损，有开箱视频和照片，能退款吗"),
        sources=[policy_source(), policy_exclusion_source(), transport_source()],
        question="2026-10-27收到，运输途中破损，有开箱视频和照片，能退款吗", today=date(2026, 10, 30),
    )
    assert two_days["conditions"]["within_transport_window"]["status"] == "unknown"
    assert three_days["conditions"]["within_transport_window"]["status"] == "not_met"


def test_relative_date_is_not_replayed_after_history_window_changes():
    order = query_order.invoke({"order_id": "7730"})
    first = build_refund_case(
        order_id="7730", order_data=order, messages=messages("昨天收到，商品完好，不影响二次销售"),
        sources=[policy_source(), policy_exclusion_source()],
        question="昨天收到，商品完好，不影响二次销售", today=date(2026, 10, 30),
    )
    later = build_refund_case(
        order_id="7730", order_data=order, messages=messages("昨天收到，商品完好，不影响二次销售"),
        sources=[policy_source(), policy_exclusion_source()], previous=first,
        question="昨天收到，商品完好，不影响二次销售", today=date(2026, 11, 10),
    )
    assert later["customer_statements"]["received"]["received_on"] == "2026-10-29"
    assert later["conditions"]["within_return_window"]["status"] == "not_met"


def test_asking_about_photos_does_not_count_as_submitting_them():
    order = query_order.invoke({"order_id": "7730"})
    case = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("运输途中破损，昨天收到，需要我提供照片和视频吗？"),
        sources=[policy_source(), policy_exclusion_source(), transport_source()],
        question="运输途中破损，昨天收到，需要我提供照片和视频吗？", today=date(2026, 10, 30),
    )
    assert case["conditions"]["damage_evidence"]["status"] == "unknown"
    assert case["decision"]["allowed"] is False


def test_return_window_is_recomputed_on_later_turns():
    order = query_order.invoke({"order_id": "7730"})
    question = "2026-10-01收到，商品完好，不影响二次销售，能退吗"
    case = build_refund_case(
        order_id="7730", order_data=order, messages=messages(question),
        sources=[policy_source(), policy_exclusion_source()], question=question,
        today=date(2026, 10, 30),
    )
    assert case["conditions"]["within_return_window"]["status"] == "not_met"
    later = build_refund_case(
        order_id="7730", order_data=order, messages=messages(question),
        sources=[policy_source(), policy_exclusion_source()], previous=case, question=question,
        today=date(2026, 11, 10),
    )
    assert later["conditions"]["within_return_window"]["status"] == "not_met"
    assert later["decision"]["allowed"] is False


def test_future_or_vague_received_dates_stay_unknown():
    order = query_order.invoke({"order_id": "7730"})
    future = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("2026-12-31收到，商品完好，不影响二次销售，能退吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="2026-12-31收到，商品完好，不影响二次销售，能退吗", today=date(2026, 10, 30),
    )
    vague = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("这几天收到，商品完好，不影响二次销售，能退吗"),
        sources=[policy_source(), policy_exclusion_source()],
        question="这几天收到，商品完好，不影响二次销售，能退吗", today=date(2026, 10, 30),
    )
    assert future["customer_statements"]["received"]["status"] == "unknown"
    assert future["conditions"]["within_return_window"]["status"] == "unknown"
    assert vague["customer_statements"]["received"]["received_on"] is None
    assert vague["conditions"]["within_return_window"]["status"] == "unknown"


def test_explicit_windows_and_condition_failures_are_not_overwritten_by_neutral_text():
    order = query_order.invoke({"order_id": "7730"})
    first = build_refund_case(
        order_id="7730", order_data=order,
        messages=messages("一周多前收到，商品有划痕"),
        sources=[policy_source(), policy_exclusion_source()],
        question="一周多前收到，商品有划痕", today=date(2026, 10, 30),
    )
    assert first["customer_statements"]["received"]["status"] == "not_met"
    assert first["conditions"]["item_intact"]["status"] == "not_met"
    follow_up = build_refund_case(
        order_id="7730", order_data=order, messages=messages("我收到货了"),
        sources=[policy_source(), policy_exclusion_source()], previous=first,
        question="我收到货了", today=date(2026, 10, 30),
    )
    assert follow_up["customer_statements"]["received"]["status"] == "not_met"
    assert follow_up["conditions"]["item_intact"]["status"] == "not_met"


def test_model_input_refund_case_keeps_facts_and_hides_action_permission_path():
    order = {
        **query_order.invoke({"order_id": "1001"}),
        "logistics": {"status": "已揽件"},
        "delivery_record": "物流记录显示尚未签收",
    }
    question = "这笔订单如果拒收，该怎样办理退货退款？"
    case = build_refund_case(
        order_id="1001", order_data=order, messages=messages(question),
        sources=[policy_source(), policy_exclusion_source()], question=question,
        today=date(2026, 10, 31),
    )
    finalized = finalize_refund_case(
        case, model_eligibility_confirmed=False, order_confirmation_required=False,
    )
    trace_case = model_refund_case(finalized)
    prompt_case = prompt_refund_case(finalized)

    assert prompt_case is not None and trace_case is not None
    assert set(prompt_case["decision"]) == {
        "allowed", "model_eligibility_confirmed", "order_confirmation_required",
    }
    assert prompt_case["decision"] == {
        "allowed": trace_case["decision"]["allowed"],
        "model_eligibility_confirmed": trace_case["decision"]["model_eligibility_confirmed"],
        "order_confirmation_required": trace_case["decision"]["order_confirmation_required"],
    }
    assert prompt_case["request"] == trace_case["request"]
    assert prompt_case["order_id"] == trace_case["order_id"]
    assert prompt_case["customer_statements"] == trace_case["customer_statements"]
    assert prompt_case["order_facts"] == trace_case["order_facts"]
    assert prompt_case["conditions"] == trace_case["conditions"]
    assert prompt_case["policy_conditions"] == trace_case["policy_conditions"]
    assert "processed_messages" not in prompt_case
    assert trace_case["decision"]["applicable_path"] == "ordinary_return"
    assert trace_case["decision"]["required_conditions"]
    assert trace_case["decision"]["reasons"]
    assert finalized["decision"]["applicable_path"] == "ordinary_return"
    assert prompt_refund_case(None) is None

    confirmed = prompt_refund_case(finalize_refund_case(
        case, model_eligibility_confirmed=True, order_confirmation_required=True,
    ))
    assert confirmed is not None
    assert confirmed["decision"] == {
        "allowed": False,
        "model_eligibility_confirmed": True,
        "order_confirmation_required": True,
    }
