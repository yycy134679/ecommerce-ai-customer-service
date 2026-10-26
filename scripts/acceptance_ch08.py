"""用现有真实模型、MySQL 和 MCP 验收第八章；只有 --live 才调用模型。"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.agent.intent import ChatIntentClassifier, IntentClassifier
from app.config import load_settings
from app.db.models import Ticket, ToolAuditLog
from app.factory import create_app


def parse_sse(text):
    events = []
    for block in text.replace('\r\n', '\n').split('\n\n'):
        name, lines = None, []
        for line in block.splitlines():
            if line.startswith('event:'):
                name = line[6:].strip()
            elif line.startswith('data:'):
                lines.append(line[5:].strip())
        if name and lines:
            events.append({'event': name, 'data': json.loads('\n'.join(lines))})
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='已获用户授权，允许真实模型调用与验收建单')
    parser.add_argument('--output', type=Path, help='新建报告目录，不覆盖已有目录')
    args = parser.parse_args()
    if not args.live:
        parser.error('真实验收需要用户授权并显式传入 --live')
    run_id = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:6]
    output = (args.output or Path('data/ch08-acceptance') / run_id).resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = load_settings().model_copy(update={'checkpoint_path': output / 'checkpoints.sqlite'})
    app = create_app(settings)
    report = {'run_id': run_id, 'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'models': {'agent': settings.llm_model, 'intent_backend': settings.intent_backend,
                         'intent': settings.intent_model or settings.llm_model, 'jev': settings.jev_model},
              'database': 'MySQL' if settings.database_url.startswith('mysql') else 'SQLite',
              'scenarios': [], 'classifications': []}

    def save():
        (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    def rows(cid):
        with app.state.database.session() as session:
            tickets = [{'ticket_no': item.ticket_no, 'ticket_type': item.ticket_type, 'description': item.description}
                       for item in session.scalars(select(Ticket).where(Ticket.conversation_id == cid))]
            audits = [{'tool_call_id': item.tool_call_id, 'name': item.tool_name, 'source': item.tool_source,
                       'server': item.mcp_server, 'arguments': item.arguments, 'summary': item.result_summary,
                       'status': item.status, 'error': item.error_message, 'retries': item.retry_count, 'duration_ms': item.duration_ms}
                      for item in session.scalars(select(ToolAuditLog).where(ToolAuditLog.conversation_id == cid).order_by(ToolAuditLog.id))]
        return tickets, audits

    classifier = app.state.intent_model
    if not isinstance(classifier, IntentClassifier):
        classifier = ChatIntentClassifier(classifier, settings.structured_output_method)
    with TestClient(app) as client:
        def chat(scenario, message=None, *, confirm=None, pending=None):
            started = monotonic()
            body = {'session_id': scenario['session_id']}
            path = '/chat/stream'
            if message is not None:
                body['message'] = message
            else:
                path = '/api/actions/resume'
                body.update(confirmed=confirm, confirmation_id=pending['confirmation_id'])
            response = client.post(path, json=body)
            events = parse_sse(response.text) if response.status_code == 200 else []
            snapshot = client.portal.call(app.state.agent_runtime.graph.aget_state,
                                        {'configurable': {'thread_id': scenario['session_id']}})
            trace = snapshot.values.get('trace', {})
            step = {'message': message, 'confirmation': confirm, 'http_status': response.status_code,
                    'seconds': round(monotonic() - started, 3), 'events': events,
                    'answer': ''.join(item['data'].get('content', '') for item in events if item['event'] == 'token'),
                    'trace': {key: trace.get(key) for key in ('intent', 'intent_status', 'intent_error', 'route',
                        'intent_backend', 'intent_candidate', 'intent_probabilities', 'intent_scope_action',
                        'intent_fallback_used', 'intent_elapsed_ms', 'agent_tools', 'token_usage')}}
            scenario['steps'].append(step)
            scenario['tickets'], scenario['audits'] = rows(scenario['session_id'])
            save()
            print(json.dumps({'scenario': scenario['name'], 'step': len(scenario['steps']), 'seconds': step['seconds'],
                              'intent': trace.get('intent'), 'events': [item['event'] for item in events],
                              'answer': step['answer'], 'tickets': len(scenario['tickets'])}, ensure_ascii=False), flush=True)
            return next((item['data'] for item in events if item['event'] == 'interrupt'), None)

        def scenario(name):
            item = {'name': name, 'session_id': f'ch08-live-{run_id}-{name}', 'steps': [], 'checks': {}, 'tickets': [], 'audits': []}
            report['scenarios'].append(item)
            return item

        item = scenario('logistics')
        chat(item, '请查询订单1001的物流轨迹，告诉我承运商、当前位置和最新进度。')
        item['checks'] = {'ordered_lookup': any(row['name'] == 'query_order' and row['status'] == '成功' for row in item['audits']),
                          'mcp_logistics': any(row['name'] == 'query_logistics' and row['source'] == 'mcp' and row['server'] == 'logistics' and row['status'] == '成功' for row in item['audits']),
                          'answered': bool(item['steps'][-1]['answer'])}
        save()

        item = scenario('ticket-confirm')
        pending = chat(item, '帮我建个工单')
        item['checks']['asks_without_fabrication'] = pending is None and bool(item['steps'][-1]['answer']) and not item['tickets'] and not any(row['name'] == 'create_ticket' and row['status'] == '成功' for row in item['audits'])
        if pending:
            chat(item, confirm=False, pending=pending)
        pending = chat(item, '订单1001，我买的猫砂盆外壳漏电，需要报修。工单类型选维修，问题描述写猫砂盆外壳漏电，需要维修并请客服跟进。请给我看工单预览。')
        item['checks']['preview_before_write'] = bool(pending and pending.get('kind') == 'confirm_ticket' and not item['tickets'])
        if pending and pending.get('kind') == 'confirm_ticket':
            chat(item, confirm=True, pending=pending)
        item['checks']['one_ticket'] = len(item['tickets']) == 1
        item['checks']['ticket_number_in_answer'] = bool(item['tickets'] and item['tickets'][0]['ticket_no'] in item['steps'][-1]['answer'])
        item['checks']['success_audit'] = any(row['name'] == 'create_ticket' and row['status'] == '成功' and row['retries'] == 0 for row in item['audits'])
        save()

        item = scenario('ticket-cancel')
        pending = chat(item, '订单1002的商品外壳破损，请帮我建个投诉工单。工单类型选投诉，问题描述写收到商品外壳破损，需要客服核实处理，先给我看预览。')
        item['checks']['preview_before_write'] = bool(pending and pending.get('kind') == 'confirm_ticket' and not item['tickets'])
        if pending and pending.get('kind') == 'confirm_ticket':
            chat(item, confirm=False, pending=pending)
        item['checks']['no_ticket'] = not item['tickets']
        item['checks']['permission_denied_audit'] = any(row['name'] == 'create_ticket' and row['status'] == '权限拒绝' for row in item['audits'])
        save()

        item = scenario('read-only')
        pending = chat(item, '请只查订单1001的状态，不要帮我建工单。')
        item['checks'] = {'no_preview': pending is None, 'no_ticket': not item['tickets'],
                          'no_write_call': not any(row['name'] == 'create_ticket' for row in item['audits']),
                          'answered': bool(item['steps'][-1]['answer'])}
        save()

        for text in ('帮我建个工单', '猫砂盆漏电了，帮我建工单跟进', '我要转人工客服', '请人工客服帮忙跟进订单1001'):
            started = monotonic()
            try:
                result = client.portal.call(classifier.classify, text, [])
                entry = {'text': text, 'label': result.decision.intent, 'confidence': result.decision.confidence,
                         'diagnostics': result.diagnostics, 'usage': result.usage, 'passed': result.decision.intent == '人工'}
            except Exception as exc:
                entry = {'text': text, 'error_type': type(exc).__name__, 'passed': False}
            entry['seconds'] = round(monotonic() - started, 3)
            report['classifications'].append(entry)
            save()
            print(json.dumps({'classification': text, 'label': entry.get('label'), 'passed': entry['passed']}, ensure_ascii=False), flush=True)

    report['passed'] = all(all(item['checks'].values()) for item in report['scenarios']) and all(item['passed'] for item in report['classifications'])
    report['completed_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    save()
    print(json.dumps({'passed': report['passed'], 'report': str(output / 'report.json')}, ensure_ascii=False), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
