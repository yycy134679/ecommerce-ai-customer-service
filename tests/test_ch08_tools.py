"""从聊天接口和统一引擎验证第八章的外部行为。"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.tools import tool
from sqlalchemy import select

from app.db.models import ToolAuditLog
from app.repositories.conversations import ensure_conversation
from app.tools.executor import ToolContext, execute_tool
from app.tools.registry import ToolRegistry, ToolSpec
from tests.fakes import FakeChatModel
from tests.helpers import parse_sse, ticket_rows


def ticket_model(*, missing=False):
    return FakeChatModel(structured_args={"intent": "人工", "confidence": .99}, turns=[
        {"text": "请说明需要登记的具体问题。"} if missing else
        {"tool_calls": [{"id": "ticket-1", "name": "create_ticket", "args": {"ticket_type": "维修", "description": "猫砂盆漏电，需要维修"}}]},
        {"text": "工单处理结果已收到。"},
    ])


def audits(app):
    with app.state.database.session() as session:
        return list(session.scalars(select(ToolAuditLog).order_by(ToolAuditLog.id)))


@pytest.mark.parametrize("confirmed", [True, False])
def test_ticket_preview_and_resume(make_app, confirmed):
    app = make_app(ticket_model())
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={"session_id": "ticket", "message": "订单 1001 的猫砂盆漏电了，帮我建个工单维修"}).text)
        assert events[-1][0] == "interrupt", events
        preview = events[-1][1]
        assert preview['kind'] == 'confirm_ticket'
        assert preview['preview']['description'] == '猫砂盆漏电，需要维修'
        assert preview['preview']['order_id'] == '1001'
        assert ticket_rows(app) == []
        assert [row for row in audits(app) if row.tool_name == 'create_ticket'] == []
        body = {"session_id": "ticket", "confirmed": confirmed, "confirmation_id": preview['confirmation_id']}
        result = client.post('/api/actions/resume', json=body)
        assert result.status_code == 200
        assert parse_sse(result.text)[-1][0] == 'done', result.text
        assert len(ticket_rows(app)) == int(confirmed)
        assert client.post('/api/actions/resume', json=body).status_code == 409
    rows = [row for row in audits(app) if row.tool_name == 'create_ticket']
    assert len(rows) == 1
    assert rows[0].status == ('成功' if confirmed else '权限拒绝')
    assert rows[0].conversation_id == 'ticket'
    assert rows[0].retry_count == 0


def test_missing_description_is_returned_without_preview(make_app):
    model = ticket_model()
    model.turns[0] = {"tool_calls": [{"id": "bad", "name": "create_ticket", "args": {"ticket_type": "维修"}}]}
    app = make_app(model)
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={"session_id": "missing", "message": "订单 1001 的猫砂盆漏电，帮我建个工单"}).text)
    assert not any(name == 'interrupt' for name, _ in events)
    assert [row for row in audits(app) if row.tool_name == 'create_ticket'][0].status == '校验拦下'
    assert not ticket_rows(app)


def test_order_required_ticket_asks_before_preview_and_accepts_later_order(make_app):
    model = FakeChatModel(structured_args={"intent": "人工", "confidence": .99}, turns=[
        {"tool_calls": [{"id": "ticket-1", "name": "create_ticket",
                         "args": {"ticket_type": "维修", "description": "自动饮水机漏水，需要维修"}}]},
        {"text": "请提供购买自动饮水机的订单号。"},
        {"tool_calls": [{"id": "ticket-2", "name": "create_ticket",
                         "args": {"ticket_type": "维修", "description": "自动饮水机漏水，需要维修"}}]},
        {"text": "已受理。"},
    ])
    app = make_app(model)
    with TestClient(app) as client:
        first = parse_sse(client.post('/chat/stream', json={
            "session_id": "need-order", "message": "自动饮水机漏水了，帮我建个工单维修",
        }).text)
        assert not any(name == "interrupt" for name, _ in first)
        state = client.portal.call(
            app.state.agent_runtime.graph.aget_state, {"configurable": {"thread_id": "need-order"}},
        ).values
        assert state["ticket_draft"]["status"] == "needs_order"
        assert state["ticket_requested"] is True
        assert not ticket_rows(app)
        second = parse_sse(client.post('/chat/stream', json={
            "session_id": "need-order", "message": "订单 2002 的自动饮水机漏水了，帮我建个工单维修",
        }).text)
        assert second[-1][0] == "interrupt"
        preview = second[-1][1]
        assert preview["preview"]["order_id"] == "2002"
        assert preview["preview"]["product_name"] == "自动饮水机"
        result = client.post('/api/actions/resume', json={
            "session_id": "need-order", "confirmed": True,
            "confirmation_id": preview["confirmation_id"],
        })
        assert result.status_code == 200
    rows = ticket_rows(app)
    assert len(rows) == 1 and rows[0].order_id == "2002"
    assert [row.status for row in audits(app) if row.tool_name == 'create_ticket'] == ['权限拒绝', '成功']


def test_ticket_uses_order_from_recent_dialogue(make_app):
    model = FakeChatModel(
        structured_queue=[{"intent": "售后", "confidence": .95}, {"intent": "人工", "confidence": .99}],
        turns=[
            {"tool_calls": [{"id": "ticket-1", "name": "create_ticket",
                             "args": {"ticket_type": "补发", "description": "智能猫砂盆缺少电源适配器，需要补发"}}]},
            {"text": "已受理。"},
        ],
    )
    app = make_app(model, evidence_selfcheck=False)
    with TestClient(app) as client:
        parse_sse(client.post('/chat/stream', json={
            "session_id": "recent-order", "message": "订单 1001 的智能猫砂盆收到时少了电源适配器，怎么办？",
        }).text)
        events = parse_sse(client.post('/chat/stream', json={
            "session_id": "recent-order", "message": "帮我建个工单登记一下。",
        }).text)
        assert events[-1][0] == "interrupt"
        preview = events[-1][1]
        assert preview["preview"]["order_id"] == "1001"
        assert preview["preview"]["product_name"] == "智能猫砂盆"
        result = client.post('/api/actions/resume', json={
            "session_id": "recent-order", "confirmed": True,
            "confirmation_id": preview["confirmation_id"],
        })
        assert result.status_code == 200
    rows = ticket_rows(app)
    assert len(rows) == 1 and rows[0].order_id == "1001" and rows[0].ticket_type == "补发"


def test_exchange_ticket_uses_order_from_recent_dialogue(make_app):
    model = FakeChatModel(
        structured_queue=[{"intent": "售后", "confidence": .95}, {"intent": "人工", "confidence": .99}],
        turns=[
            {"tool_calls": [{"id": "ticket-1", "name": "create_ticket",
                             "args": {"ticket_type": "换货", "description": "智能猫砂盆需要更换同款"}}]},
            {"text": "已受理。"},
        ],
    )
    app = make_app(model, evidence_selfcheck=False)
    with TestClient(app) as client:
        parse_sse(client.post('/chat/stream', json={
            "session_id": "exchange-order", "message": "订单 1001 的智能猫砂盆想换个同款，怎么办？",
        }).text)
        events = parse_sse(client.post('/chat/stream', json={
            "session_id": "exchange-order", "message": "帮我建个换货工单",
        }).text)
        assert events[-1][0] == "interrupt", events
        preview = events[-1][1]
        assert preview["preview"]["order_id"] == "1001"
        assert preview["preview"]["ticket_type"] == "换货"
        assert preview["preview"]["product_name"] == "智能猫砂盆"
        result = client.post('/api/actions/resume', json={
            "session_id": "exchange-order", "confirmed": True,
            "confirmation_id": preview["confirmation_id"],
        })
        assert result.status_code == 200
    rows = ticket_rows(app)
    assert len(rows) == 1 and rows[0].order_id == "1001" and rows[0].ticket_type == "换货"


def test_ticket_rejects_order_with_different_product(make_app):
    model = FakeChatModel(structured_args={"intent": "人工", "confidence": .99}, turns=[
        {"tool_calls": [{"id": "ticket-1", "name": "create_ticket",
                         "args": {"ticket_type": "维修", "description": "自动饮水机漏水，需要维修"}}]},
        {"text": "请提供购买自动饮水机的订单号。"},
    ])
    app = make_app(model)
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={
            "session_id": "mismatch-order",
            "message": "订单 1001 的自动饮水机漏水了，帮我建个工单维修",
        }).text)
        state = client.portal.call(
            app.state.agent_runtime.graph.aget_state, {"configurable": {"thread_id": "mismatch-order"}},
        ).values
    assert not any(name == "interrupt" for name, _ in events)
    assert state["ticket_draft"]["status"] == "order_mismatch"
    assert not ticket_rows(app)
    assert [row.status for row in audits(app) if row.tool_name == 'create_ticket'] == ['权限拒绝']


def test_consult_ticket_does_not_require_order(make_app):
    model = FakeChatModel(structured_args={"intent": "人工", "confidence": .99}, turns=[
        {"tool_calls": [{"id": "ticket-1", "name": "create_ticket",
                         "args": {"ticket_type": "咨询", "description": "咨询猫粮保存方法"}}]},
        {"text": "已记录。"},
    ])
    app = make_app(model)
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={
            "session_id": "consult", "message": "帮我建个工单咨询猫粮保存方法",
        }).text)
        assert events[-1][0] == "interrupt"
        preview = events[-1][1]
        assert "order_id" not in preview["preview"]
        result = client.post('/api/actions/resume', json={
            "session_id": "consult", "confirmed": True,
            "confirmation_id": preview["confirmation_id"],
        })
        assert result.status_code == 200
    rows = ticket_rows(app)
    assert len(rows) == 1 and rows[0].ticket_type == "咨询" and rows[0].order_id is None


def test_unsolicited_ticket_is_denied(make_app):
    app = make_app(ticket_model())
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={"session_id": "unsolicited", "message": "查一下我的订单"}).text)
    assert not any(name == 'interrupt' for name, _ in events)
    assert audits(app)[0].status == '权限拒绝'


def test_new_message_invalidates_preview(make_app):
    model = ticket_model()
    app = make_app(model)
    with TestClient(app) as client:
        pending = parse_sse(client.post('/chat/stream', json={"session_id": "abandon", "message": "订单 1001 的猫砂盆漏电，帮我建工单"}).text)[-1][1]
        client.post('/chat/stream', json={"session_id": "abandon", "message": "不用建工单了"})
        assert client.post('/api/actions/resume', json={"session_id": "abandon", "confirmation_id": pending['confirmation_id'], "confirmed": True}).status_code == 409
    assert not ticket_rows(app)
    assert [row for row in audits(app) if row.tool_name == 'create_ticket'][0].status == '权限拒绝'


def test_runtime_registration_visible_to_agent(make_app):
    @tool
    def ch08_demo() -> dict:
        """返回第八章演示信息。"""
        return {"message": "动态注册成功"}
    model = FakeChatModel(structured_args={"intent": "订单", "confidence": .99}, turns=[{"tool_calls": [{"id": "new", "name": "ch08_demo", "args": {}}]}, {"text": "动态注册成功"}])
    app = make_app(model)
    with TestClient(app) as client:
        app.state.tool_registry.register(ToolSpec(ch08_demo, '演示'))
        events = parse_sse(client.post('/chat/stream', json={"session_id": "new", "message": "查询演示信息"}).text)
    assert 'ch08_demo' in model.bind_calls[0]['names']
    assert events[-1][0] == 'done'
    assert audits(app)[0].status == '成功'


@pytest.mark.parametrize('write', [False, True])
def test_timeout_retry_and_audit(make_app, write):
    count = []
    @tool
    async def delayed() -> dict:
        """延迟测试。"""
        count.append(1)
        await asyncio.sleep(1)
        return {}
    app = make_app(FakeChatModel())
    registry = ToolRegistry([ToolSpec(delayed, '延迟', permission='write' if write else 'read')])
    result = asyncio.run(execute_tool(registry, {"id": "timeout", "name": "delayed", "args": {}},
                        ToolContext(app.state.database, None, confirmed_call_id='timeout', ticket_requested=True), .01, 2))
    assert result.status == '超时'
    assert len(count) == (1 if write else 3)
    row = audits(app)[0]
    assert row.retry_count == (0 if write else 2)
    assert row.duration_ms > 0


def test_json_schema_rejects_coercion_and_audit_failure_does_not_block(make_app, monkeypatch):
    @tool
    def number(value: int) -> dict:
        """仅接受整数。"""
        return {'value': value}
    app = make_app(FakeChatModel())
    registry = ToolRegistry([ToolSpec(number, '整数')])
    context = ToolContext(app.state.database, None)
    result = asyncio.run(execute_tool(registry, {'id': 'wrong', 'name': 'number', 'args': {'value': '1'}}, context, 1, 2))
    assert result.status == '校验拦下'
    def broken(*args, **kwargs):
        raise RuntimeError('审计故障')
    monkeypatch.setattr('app.tools.executor.insert_tool_audit', broken)
    result = asyncio.run(execute_tool(registry, {'id': 'ok', 'name': 'number', 'args': {'value': 1}}, context, 1, 2))
    assert result.ok and result.data == {'value': 1}


def test_request_survives_follow_up_and_reply_contains_ticket_number(make_app):
    model = FakeChatModel(
        structured_queue=[{'intent': '人工', 'confidence': .99}, {'intent': '售后', 'confidence': .99}],
        turns=[{'text': '请描述需要登记的问题。'},
               {'tool_calls': [{'id': 'follow-up', 'name': 'create_ticket', 'args': {'ticket_type': '维修', 'description': '猫砂盆漏电，需要维修'}}]},
               {'text': '已提交，请保留工单号。'}])
    app = make_app(model)
    with TestClient(app) as client:
        first = parse_sse(client.post('/chat/stream', json={'session_id': 'follow', 'message': '帮我建个工单'}).text)
        assert first[-1][0] == 'done'
        assert not ticket_rows(app)
        second = parse_sse(client.post('/chat/stream', json={'session_id': 'follow', 'message': '订单 1001 的猫砂盆漏电，需要维修'}).text)
        assert second[-1][1]['kind'] == 'confirm_ticket'
        confirmation_id = second[-1][1]['confirmation_id']
        assert client.post('/api/actions/resume', json={'session_id': 'another', 'confirmation_id': confirmation_id, 'confirmed': True}).status_code == 409
        assert client.post('/api/actions/resume', json={'session_id': 'follow', 'confirmation_id': 'old', 'confirmed': True}).status_code == 409
        result = parse_sse(client.post('/api/actions/resume', json={'session_id': 'follow', 'confirmation_id': confirmation_id, 'confirmed': True}).text)
        number = ticket_rows(app)[0].ticket_no
        assert number in ''.join(data['content'] for name, data in result if name == 'token')


def test_pending_ticket_does_not_hijack_explicit_topic_change(make_app):
    model = FakeChatModel(
        structured_queue=[{'intent': '人工', 'confidence': .99}, {'intent': '物流', 'confidence': .99},
                          {'intent': '人工', 'confidence': .99}],
        turns=[{'text': '请描述需要登记的问题。'}, {'text': '请提供订单号。'},
               {'tool_calls': [{'id': 'new-ticket', 'name': 'create_ticket',
                                'args': {'ticket_type': '维修', 'description': '猫砂盆漏电'}}]}])
    app = make_app(model)
    with TestClient(app) as client:
        parse_sse(client.post('/chat/stream', json={'session_id': 'switch', 'message': '帮我建个工单'}).text)
        result = parse_sse(client.post('/chat/stream', json={'session_id': 'switch', 'message': '那物流呢'}).text)
        assert result[-1][0] == 'done'
        assert not ticket_rows(app)
        result = parse_sse(client.post('/chat/stream', json={'session_id': 'switch', 'message': '订单 1001 的猫砂盆漏电，帮我建工单'}).text)
        assert result[-1][1]['kind'] == 'confirm_ticket'
        assert not ticket_rows(app)


def test_mixed_batch_waits_for_confirmation_and_runs_other_tools_once(make_app):
    count = []
    @tool
    def record_read() -> dict:
        """记录只读调用次数。"""
        count.append(1)
        return {'count': len(count)}
    model = ticket_model()
    model.turns[0]['tool_calls'].append({'id': 'read', 'name': 'record_read', 'args': {}})
    app = make_app(model)
    app.state.tool_registry.register(ToolSpec(record_read, '只读'))
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={'session_id': 'mixed', 'message': '订单 1001 的猫砂盆漏电，帮我建工单'}).text)
        assert count == []
        assert [row for row in audits(app) if row.tool_name == 'create_ticket'] == []
        client.post('/api/actions/resume', json={'session_id': 'mixed', 'confirmation_id': events[-1][1]['confirmation_id'], 'confirmed': False})
    assert count == [1]
    assert len([row for row in audits(app) if row.tool_name == 'create_ticket']) == 1
    assert len(audits(app)) == 3


def test_confirmed_ticket_timeout_has_no_retry_and_no_late_demo_write(make_app):
    app = make_app(ticket_model(), tool_timeout_seconds=.01, demo_ticket_delay_seconds=.2)
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={'session_id': 'slow-write', 'message': '订单 1001 的猫砂盆漏电，帮我建工单'}).text)
        response = client.post('/api/actions/resume', json={'session_id': 'slow-write', 'confirmed': True, 'confirmation_id': events[-1][1]['confirmation_id']})
        assert parse_sse(response.text)[-1][0] == 'done'
        client.portal.call(asyncio.sleep, .25)
    assert ticket_rows(app) == []
    rows = [row for row in audits(app) if row.tool_name == 'create_ticket']
    assert len(rows) == 1
    assert rows[0].status == '超时' and rows[0].retry_count == 0


def test_lookup_empty_result_is_not_retried(make_app):
    count = []
    @tool
    def empty() -> list:
        """模拟查询落空。"""
        count.append(1)
        return []
    app = make_app(FakeChatModel())
    result = asyncio.run(execute_tool(ToolRegistry([ToolSpec(empty, '空结果')]),
                                     {'id': 'empty', 'name': 'empty', 'args': {}},
                                     ToolContext(app.state.database, None), 1, 2))
    assert result.ok and result.data == [] and count == [1]


def test_write_permission_cannot_come_from_model_arguments(make_app):
    app = make_app(FakeChatModel())
    call = {'id': 'forged', 'name': 'create_ticket', 'args': {'ticket_type': '维修', 'description': '漏电', 'confirmed': True}}
    result = asyncio.run(execute_tool(app.state.tool_registry, call, ToolContext(app.state.database, None), 1, 2))
    assert result.status == '权限拒绝'
    assert not ticket_rows(app)


def test_order_tool_checks_customer_identity_before_reading(make_app):
    from app.tools.business import list_customer_orders
    app = make_app(FakeChatModel())
    ids = {str(item['order_id']) for item in list_customer_orders('guest')}
    foreign = next(str(n) for n in range(3000, 9999) if str(n) not in ids)
    async def lookup(customer, order):
        return await execute_tool(app.state.tool_registry,
                                  {'id': 'order', 'name': 'query_order', 'args': {'order_id': order}},
                                  ToolContext(app.state.database, None, customer_id=customer), 1, 0)
    assert asyncio.run(lookup('guest', '1001')).ok
    denied = asyncio.run(lookup('guest', foreign))
    assert not denied.ok and denied.error == '没有找到您的这笔订单'
    empty = asyncio.run(lookup('', '1001'))
    assert not empty.ok and empty.error == denied.error
    invalid = asyncio.run(lookup('guest', 'not-valid!'))
    assert not invalid.ok and invalid.error == denied.error


def test_chat_order_lookup_cannot_read_another_demo_customers_order(make_app):
    from app.agent.react import ORDER_LOOKUP_NOT_FOUND_REPLY
    from app.tools.business import list_customer_orders
    owned = {str(item['order_id']) for item in list_customer_orders('guest')}
    foreign = next(str(n) for n in range(3000, 9999) if str(n) not in owned)
    model = FakeChatModel(structured_args={'intent': '订单', 'confidence': .99}, turns=[
        {'tool_calls': [{'id': 'lookup', 'name': 'query_order', 'args': {'order_id': foreign}}]},
        {'text': '没有找到您的这笔订单，请核对订单号。'},
    ])
    app = make_app(model)
    with TestClient(app) as client:
        events = parse_sse(client.post('/chat/stream', json={'session_id': 'foreign', 'message': f'查询订单{foreign}'}).text)
    tool_end = next(data for name, data in events if name == 'tool_end')
    assert tool_end['ok'] is False
    assert ''.join(data['content'] for name, data in events if name == 'token') == ORDER_LOOKUP_NOT_FOUND_REPLY
    assert len(model.seen) == 1


def test_registry_keeps_first_name_and_does_not_register_builtin_logistics(make_app):
    app = make_app(FakeChatModel())
    registry = app.state.tool_registry
    assert registry.get('query_logistics') is None
    spec = registry.get('query_order')
    assert not registry.register(ToolSpec(spec.tool, '覆盖', source='mcp', mcp_server='untrusted', permission='deny'))
    assert registry.get('query_order') is spec


def test_expired_confirmation_cannot_confirm_new_preview_with_same_model_call_id(make_app):
    model = ticket_model()
    model.turns.insert(1, dict(model.turns[0]))
    app = make_app(model)
    with TestClient(app) as client:
        first = parse_sse(client.post('/chat/stream', json={'session_id': 'stale', 'message': '订单 1001 的猫砂盆漏电，帮我建工单'}).text)[-1][1]
        second = parse_sse(client.post('/chat/stream', json={'session_id': 'stale', 'message': '订单 1001 的猫砂盆漏水，也帮我建工单'}).text)[-1][1]
        assert first['tool_call_id'] == second['tool_call_id']
        assert first['confirmation_id'] != second['confirmation_id']
        assert client.post('/api/actions/resume', json={'session_id': 'stale', 'confirmation_id': first['confirmation_id'], 'confirmed': True}).status_code == 409
        result = client.post('/api/actions/resume', json={'session_id': 'stale', 'confirmation_id': second['confirmation_id'], 'confirmed': False})
        assert result.status_code == 200
    assert not ticket_rows(app)
    assert [row.status for row in audits(app) if row.tool_name == 'create_ticket'] == ['权限拒绝', '权限拒绝']


def test_disappeared_mcp_tool_keeps_original_audit_source(make_app):
    app = make_app(FakeChatModel())
    result = asyncio.run(execute_tool(ToolRegistry(), {'id': 'gone', 'name': 'query_logistics', 'args': {}},
        ToolContext(app.state.database, None, origins={'query_logistics': {'source': 'mcp', 'mcp_server': 'logistics'}}), 1, 0))
    assert not result.ok
    assert audits(app)[0].tool_source == 'mcp' and audits(app)[0].mcp_server == 'logistics'
