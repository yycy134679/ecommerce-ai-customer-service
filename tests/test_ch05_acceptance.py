from scripts.acceptance_ch05 import (
    AcceptanceReport,
    render_report,
    run_offline_acceptance,
)


def test_report_caveat_matches_mode() -> None:
    live = AcceptanceReport(mode="live", scenarios=()).as_dict()
    offline = AcceptanceReport(mode="offline", scenarios=()).as_dict()

    assert "真实聊天模型" in live["caveat"]
    assert "离线" not in live["caveat"]
    assert "离线确定性假模型" in offline["caveat"]


def test_offline_acceptance_runs_five_graph_paths_through_http_stream() -> None:
    report = run_offline_acceptance()

    assert report.mode == "offline"
    assert report.passed is True
    assert len(report.scenarios) == 5
    scenarios = {item.key: item for item in report.scenarios}

    knowledge = scenarios["knowledge"]
    assert knowledge.intent == "退款退货"
    assert knowledge.route == "退款售后"
    assert knowledge.forced_rag is True
    assert knowledge.gate_passed is True
    assert knowledge.sources > 0
    assert knowledge.agent_steps == 1
    assert knowledge.tools == ()
    assert knowledge.stop_reason == "agent_answered"
    assert "sources_before_token" in knowledge.evidence

    order = scenarios["order"]
    assert order.intent == "物流"
    assert order.route == "业务数据类"
    assert order.forced_rag is False
    assert order.gate_passed is None
    assert order.tools == ("query_order", "query_logistics")
    assert order.agent_steps > 1
    assert order.stop_reason == "agent_answered"

    complaint = scenarios["complaint"]
    assert complaint.route == "投诉"
    assert complaint.agent_steps == 0
    assert complaint.tools == ()
    assert complaint.actions == ("transfer_human", "create_ticket")
    assert complaint.tickets == 0
    assert complaint.stop_reason == "complaint_fixed_reply"

    small_talk = scenarios["small_talk"]
    assert small_talk.route == "固定话术"
    assert small_talk.agent_steps == 0
    assert small_talk.tools == ()
    assert small_talk.actions == ()
    assert small_talk.stop_reason == "small_talk_fixed_reply"

    weak = scenarios["weak_evidence"]
    assert weak.intent == "退款退货"
    assert weak.forced_rag is True
    assert weak.gate_passed is False
    assert weak.sources == 0
    assert weak.tools == ()
    assert weak.agent_steps == 0
    assert weak.actions == ()
    assert "转人工" not in weak.final_answer
    assert "建工单" not in weak.final_answer
    assert weak.stop_reason == "knowledge_low_score"
    assert weak.low_confidence is True

    rendered = render_report(report)
    assert "5/5 通过" in rendered
    assert "离线确定性假模型" in rendered
    assert "不代表真实模型" in rendered
