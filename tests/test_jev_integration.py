"""Jev 经过真实聊天图与评估入口，外部模型和 HTTP 均离线。"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeChatModel
from tests.helpers import parse_sse
from tests.test_jev_intent import JEV_CONFIG, decision, jev_http, settings
from tests.test_refund_flow import PolicyKnowledge, post_chat, refund_model, snapshot


def routed_decision(label, backend):
    payload = decision(label)
    if backend == "jev_scope":
        payload["answers"]["in_scope"] = {"type": "noul", "noul": .9}
    return payload


@pytest.mark.parametrize("backend", ["jev", "jev_scope"])
@pytest.mark.parametrize("label", ["闲聊", "其他", "投诉", "商品咨询", "订单", "物流"])
def test_chat_uses_jev_route_and_original_model_for_generation(make_app, jev_http, label, backend):
    requests, _ = jev_http(lambda _: httpx.Response(200, json=routed_decision(label, backend)))
    model = FakeChatModel(turns=[{"text": "退款政策说明。[1]"}])
    app = make_app(model, **{**JEV_CONFIG, "intent_backend": backend})
    knowledge = PolicyKnowledge()
    app.state.knowledge = knowledge
    with TestClient(app) as client:
        events = post_chat(client, text="请帮我查询", session=label)
        state = snapshot(client, app, label).values
    assert events[-1][0] == "done"
    assert not any(name == "error" for name, _ in events)
    assert state["intent"] == label and state["trace"]["intent_backend"] == backend
    assert state["trace"]["audit"]["written"]
    assert len(requests) == 1
    assert model.structured_calls == 1  # 仅指代消解，意图请求交给 Jev。
    if label == "商品咨询":
        assert knowledge.queries
        assert any(name == "sources" for name, _ in events)
        assert model.bind_calls
    elif label in {"订单", "物流"}:
        assert model.bind_calls and not knowledge.queries
    else:
        assert not model.bind_calls
        assert not knowledge.queries


@pytest.mark.parametrize("backend", ["jev", "jev_scope"])
def test_jev_refund_pauses_resumes_and_creates_ticket_only_after_form(make_app, jev_http, backend):
    requests, _ = jev_http(lambda _: httpx.Response(200, json=routed_decision("退款退货", backend)))
    model = refund_model()
    app = make_app(model, **{**JEV_CONFIG, "intent_backend": backend})
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        events = post_chat(client)
        assert [name for name, _ in events] == ["session", "interrupt"]
        chosen = next(card["order_id"] for card in events[-1][1]["orders"] if card["status"] == "待发货")
        response = client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen})
        events = parse_sse(response.text)
        assert events[-1][0] == "done"
        actions = next(data["items"] for name, data in events if name == "actions")
        assert actions == [{"type": "refund_form", "order_id": chosen}]
        state = snapshot(client, app, "refund").values
        assert state["expanded_queries"] == ["退款办理条件", "退货退款流程", "售后申请政策"]
        assert state["trace"]["audit"]["written"]
        assert state["token_usage"] == {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        assert model.structured_calls == 2  # 指代消解和扩写仍由聊天模型处理。
        from sqlalchemy import select
        from app.db.models import Ticket
        with app.state.database.session() as db:
            assert db.scalars(select(Ticket)).all() == []
        ticket = client.post("/api/actions/create-refund", json={
            "session_id": "refund", "order_id": chosen,
            "reason": "不想要了（七天无理由）", "description": "暂时不需要了",
        })
        assert ticket.status_code == 200
        with app.state.database.session() as db:
            saved = db.get(Ticket, ticket.json()["ticket_no"])
            assert saved.order_id == chosen and saved.ticket_type == "退货退款"
        assert client.post("/api/actions/resume", json={"session_id": "refund", "order_id": chosen}).status_code == 409
    assert len(requests) == 1  # 恢复时不重跑分类。


def test_consecutive_turns_classify_current_intent(make_app, jev_http):
    labels = iter(["物流", "退款退货", "物流"])
    requests, _ = jev_http(lambda _: httpx.Response(200, json=decision(next(labels))))
    model = FakeChatModel(turns=[{"text": "已发货"}, {"text": "可以查询退款政策。[1]"}, {"text": "仍在运输"}])
    app = make_app(model, **JEV_CONFIG)
    app.state.knowledge = PolicyKnowledge()
    with TestClient(app) as client:
        for message, expected in [("物流到哪了", "物流"), ("退货政策是什么", "退款退货"), ("再查物流", "物流")]:
            post_chat(client, text=message, session="drift")
            state = snapshot(client, app, "drift").values
            assert state["intent"] == expected
            assert state["trace"]["intent_backend"] == "jev"
    assert len(requests) == 3
    assert [json.loads(req.content)["state"]["当前完整问题"] for req in requests] == ["物流到哪了", "退货政策是什么", "再查物流"]


@pytest.mark.parametrize("preflight_fails", [False, True])
def test_evaluation_uses_production_jev_factory_and_preserves_reports(tmp_path, monkeypatch, jev_http, preflight_fails):
    from scripts import evaluate_intents as module
    values = settings(**JEV_CONFIG)
    chat = FakeChatModel()
    monkeypatch.setattr("app.config.load_settings", lambda: values)
    monkeypatch.setattr("app.model.build_chat_model", lambda _: chat)
    replies = iter([httpx.Response(401)]) if preflight_fails else iter([
        httpx.Response(200, json=decision("闲聊")),
        httpx.Response(200, json=decision("其他")),
        httpx.Response(500),
    ])
    requests, _ = jev_http(lambda _: next(replies))
    dataset = tmp_path / "samples.jsonl"
    dataset.write_text('\n'.join(json.dumps(row) for row in [
        {"id": "other", "text": "帮我写诗", "label": "其他"},
        {"id": "failed", "text": "帮我看看", "label": "其他"},
    ]))
    report = tmp_path / "report.json"
    args = ["--live", "--dataset", str(dataset), "--output", str(report)]
    result = module.main(args)
    payload = json.loads(report.read_text())
    if preflight_fails:
        assert result == 1 and payload["status"] == "preflight_failed"
        assert "accuracy" not in payload
        assert len(requests) == 1 and not chat.structured_seen
    else:
        assert result == 0 and payload["total"] == 2 and payload["correct"] == 1
        assert payload["other_recall"] == .5 and payload["json_parse_rate"] == .5
        assert payload["details"][1]["error"]
        assert len(requests) == 3 and chat.structured_calls == 2
        assert payload["details"][0]["classification_diagnostics"]["intent_backend"] == "jev"
    before = report.read_bytes()
    with pytest.raises(SystemExit):
        module.main(args)
    assert report.read_bytes() == before
    assert len(requests) == (1 if preflight_fails else 3)
