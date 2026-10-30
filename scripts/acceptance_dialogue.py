from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = Path('/Users/yycy/Code/python')

BUSINESS_DB = 'business.sqlite'
CHECKPOINT_DB = 'checkpoints.sqlite'
REPORT_NAME = 'report.json'
OFFLINE_NOT_APPLICABLE = '查询故障在离线测试中模拟，本实时报告不执行'
ORDER_NOT_APPLICABLE = '演示用户没有所需订单状态'
DEFAULT_MCP_LOGISTICS_URL = 'http://127.0.0.1:8101/mcp'
DEFAULT_MCP_AFTERSALES_URL = 'http://127.0.0.1:8102/mcp'
PRE_SHIPMENT_STATUSES = frozenset({'待付款', '已付款', '待发货'})
LOGISTICS_STATUS_LABELS = {
    'PICKED_UP': '已揽件', 'IN_TRANSIT': '运输中', 'DELIVERING': '派送中',
    'DELIVERED': '已签收', 'NOT_FOUND': '查无此单',
}
MCP_REQUIRED_TOOLS = {
    'logistics': ('query_logistics',),
    'aftersales': ('query_warranty', 'query_return_status'),
}

_SQLITE_BIGINT_READY = False


def install_sqlite_bigint() -> None:
    """原项目用 BigInteger 主键；SQLite 只有 INTEGER 主键才会自增。"""
    global _SQLITE_BIGINT_READY
    if _SQLITE_BIGINT_READY:
        return
    from sqlalchemy import BigInteger
    from sqlalchemy.ext.compiler import compiles

    @compiles(BigInteger, 'sqlite')
    def sqlite_bigint(_type, _compiler, **_kw):
        return 'INTEGER'

    _SQLITE_BIGINT_READY = True


def report_path(output: Path) -> Path:
    return output / REPORT_NAME


def read_env_mcp_urls(path: Path) -> dict[str, str | None]:
    """读取 .env 里最后生效的 MCP 地址；重复键按 python-dotenv 的“后值覆盖”处理。"""
    path = Path(path)
    if not path.exists():
        return {'logistics': None, 'aftersales': None}
    values = dotenv_values(path)
    return {'logistics': values.get('MCP_LOGISTICS_URL'), 'aftersales': values.get('MCP_AFTERSALES_URL')}


def parse_cases(value: str | None) -> list[str] | None:
    """把 D01,D02 解析成规范案例号；空值表示跑全套。"""
    if not value:
        return None
    result: list[str] = []
    for raw in value.split(','):
        item = raw.strip().upper()
        if not item.startswith('D') or not item[1:].isdigit():
            raise ValueError(f'无效案例号: {raw}')
        number = int(item[1:])
        if not 1 <= number <= 14:
            raise ValueError(f'案例号超出 D01–D14: {raw}')
        case_id = f'D{number:02d}'
        if case_id not in result:
            result.append(case_id)
    return result


def order_data_warnings(order: dict, *, prefix: str = '') -> list[str]:
    """订单状态与物流字段互相矛盾时留下可核对的数据告警。"""
    status = str(order.get('status') or '')
    tracking_no = str(order.get('tracking_no') or '')
    order_id = str(order.get('order_id') or '?')
    label = f'{prefix}订单 {order_id}' if prefix else f'订单 {order_id}'
    warnings: list[str] = []
    if tracking_no and status in PRE_SHIPMENT_STATUSES:
        warnings.append(f'{label} 状态为“{status}”，但已有物流单号 {tracking_no}')
    return warnings


def _as_dict(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _tool_payload(value) -> dict:
    """MCP 适配器把工具返回值包成 text content 块，这里取出第一段 JSON。"""
    if isinstance(value, list):
        for block in value:
            if isinstance(block, dict) and block.get('type') == 'text':
                payload = _as_dict(block.get('text'))
                if payload:
                    return payload
    content = getattr(value, 'content', None)
    if content is not None and content is not value:
        return _tool_payload(content)
    return _as_dict(value)


def _message_dict(message) -> dict:
    if isinstance(message, dict):
        return message
    if hasattr(message, 'model_dump'):
        return message.model_dump(mode='json')
    return {}


def tool_result_messages(messages) -> list[dict]:
    """只保留工具结果，供物流事实核对使用。"""
    results: list[dict] = []
    for message in messages or []:
        item = _message_dict(message)
        if item.get('type') not in {'tool', 'ToolMessage'} and item.get('role') != 'tool':
            continue
        results.append({
            'name': item.get('name'),
            'content': item.get('content'),
            'tool_call_id': item.get('tool_call_id'),
        })
    return results


def fact_checks_for_step(case_id: str, order_data, trace, messages, question: str = '') -> dict:
    """核对订单状态、物流工具调用和工具结果，不把模型自述当成工具事实。"""
    orders = order_data if isinstance(order_data, list) else [order_data]
    orders = [order for order in (_as_dict(item) for item in orders) if order]
    trace = trace if isinstance(trace, dict) else {}
    tool_names = []
    for item in trace.get('agent_tools') or []:
        if isinstance(item, dict) and item.get('name'):
            tool_names.append(str(item['name']))
    results = tool_result_messages(messages)
    logistics_results = [item for item in results if item.get('name') == 'query_logistics']
    warnings: list[str] = []
    for order in orders:
        warnings.extend(order_data_warnings(order))
        status = str(order.get('status') or '')
        tracking_no = str(order.get('tracking_no') or '')
        if case_id == 'D01' and '物流' in question and tracking_no and 'query_logistics' not in tool_names:
            warnings.append(f'订单 {order.get("order_id", "?")} 有物流单号，但本轮未调用 query_logistics')
        for result in logistics_results:
            payload = _as_dict(result.get('content'))
            logistics_status = str(payload.get('status') or payload.get('status_code') or '')
            if logistics_status in {'查无此单', 'NOT_FOUND'}:
                warnings.append(f'订单 {order.get("order_id", "?")} 的物流查询返回查无此单')
            if status in PRE_SHIPMENT_STATUSES and logistics_status in {'已揽件', '运输中', '派送中', '已签收',
                                                                        'PICKED_UP', 'IN_TRANSIT', 'DELIVERING', 'DELIVERED'}:
                warnings.append(f'订单 {order.get("order_id", "?")} 状态为“{status}”，但物流查询返回“{logistics_status}”')
    return {
        'orders': orders,
        'tool_names': tool_names,
        'logistics_called': 'query_logistics' in tool_names,
        'logistics_results': logistics_results,
        'warnings': list(dict.fromkeys(warnings)),
    }


class FailureCapture(logging.Handler):
    """捕获原项目证据自评抛出的结构化输出解析异常。"""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        exc = record.exc_info[1] if record.exc_info else None
        trace = ''
        if record.exc_info:
            trace = ''.join(traceback.format_exception(*record.exc_info))[-2000:]
        self.records.append({
            'logger': record.name,
            'message': record.getMessage()[-1000:],
            'exception_type': type(exc).__name__ if exc else None,
            'exception': str(exc)[-1000:] if exc else None,
            'traceback': trace,
        })


@contextmanager
def capture_selfcheck_failures():
    logger = logging.getLogger('app.core.selfcheck')
    original_level = logger.level
    if original_level == logging.NOTSET or original_level > logging.WARNING:
        logger.setLevel(logging.WARNING)
    handler = FailureCapture()
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original_level)


def detect_failures(trace, captured: list[dict] | None = None) -> list[dict]:
    """把自评异常和自评兜底单独记入报告，不能当作正常回答通过。"""
    failures: list[dict] = []
    for record in captured or []:
        if record.get('exception_type') or '证据自评' in str(record.get('message') or ''):
            failures.append({
                'type': 'self_check_exception',
                'exception_type': record.get('exception_type'),
                'message': record.get('message'),
                'exception': record.get('exception'),
            })
    trace = trace if isinstance(trace, dict) else {}
    self_check = trace.get('self_check')
    if isinstance(self_check, str) and self_check:
        failures.append({'type': 'self_check_fallback', 'detail': self_check})
    gate = trace.get('evidence_gate')
    if isinstance(gate, dict):
        check = gate.get('self_check')
        if isinstance(check, dict) and check.get('outcome') == 'error':
            failures.append({'type': 'self_check_error', 'error_type': check.get('error_type')})
        if isinstance(check, dict) and check.get('outcome') == 'insufficient':
            failures.append({'type': 'self_check_insufficient', 'reason': check.get('reason')})
    unique: list[dict] = []
    seen: set[tuple] = set()
    for item in failures:
        key = tuple(sorted((str(k), str(v)) for k, v in item.items()))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def apply_failures(item: dict, failures: list[dict]) -> None:
    if not failures:
        return
    item.setdefault('failures', []).extend(failures)
    severe = [x for x in failures if x.get('type') in {'self_check_exception', 'self_check_error'}]
    if severe:
        item['status'] = '运行失败'
        item['error'] = '证据自评异常：' + ', '.join(
            str(x.get('exception_type') or x.get('error_type') or x.get('type')) for x in severe
        )
    elif item.get('status') == '待人工判定':
        item['status'] = '需人工复核'


def finalize_comparability(report: dict) -> None:
    failures = report.get('failures') or []
    failed_cases = list(dict.fromkeys(str(item.get('case')) for item in failures if item.get('case')))
    report['comparability'] = {
        'status': '含失败，需人工复核' if failures else '待人工判定',
        'failed_cases': failed_cases,
        'note': '失败案例保留原始回答和异常；不得静默当作通过。' if failures else '',
    }


def mcp_servers_report(urls: dict[str, str], configured: dict, probe: dict | None, override: str) -> dict:
    probe = probe or {}
    servers = list(probe.get('servers') or [])
    by_name = {item.get('name'): item for item in servers if isinstance(item, dict)}
    warnings: list[str] = []
    for name, url in urls.items():
        server = by_name.get(name)
        if server is None:
            server = {'name': name, 'url': url, 'reachable': False, 'tools': [], 'error': '未返回探测结果'}
            servers.append(server)
            by_name[name] = server
        server['url'] = url
        if configured.get(name) and configured.get(name) != url:
            warnings.append(f'{name} 的 .env 地址为 {configured[name]}，本次实际使用 {url}')
        missing = [tool for tool in MCP_REQUIRED_TOOLS.get(name, ()) if tool not in (server.get('tools') or [])]
        if not server.get('reachable'):
            warnings.append(f'{name} MCP 不可达：{server.get("error") or "未知错误"}')
        elif missing:
            warnings.append(f'{name} MCP 缺少工具：{", ".join(missing)}')
        for probe in server.get('order_probes') or []:
            order_status = str(probe.get('order_status') or '')
            mcp_status = str(probe.get('mcp_status') or probe.get('mcp_status_code') or '')
            if order_status in PRE_SHIPMENT_STATUSES and mcp_status in {
                '已揽件', '运输中', '派送中', '已签收',
                'PICKED_UP', 'IN_TRANSIT', 'DELIVERING', 'DELIVERED',
            }:
                warnings.append(
                    f'订单 {probe.get("order_id")} 状态为“{order_status}”，但 MCP 物流返回“{mcp_status}”'
                )
            if mcp_status in {'查无此单', 'NOT_FOUND'}:
                warnings.append(f'订单 {probe.get("order_id")} 的 MCP 物流查询返回查无此单')
    return {'used': urls, 'configured_env': configured, 'override': override,
            'servers': servers, 'warnings': warnings}


async def probe_mcp_servers(urls: dict[str, str], orders: list[dict], timeout: float = 10.0) -> dict:
    """直接探测 MCP Server 的工具清单，并对有单号的订单做只读物流核对。"""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    connections = {name: {'transport': 'streamable_http', 'url': url}
                   for name, url in urls.items() if url}
    client = MultiServerMCPClient(connections, handle_tool_errors=False)
    servers: list[dict] = []
    for name, connection in connections.items():
        url = connection['url']
        item: dict = {'name': name, 'url': url, 'reachable': False, 'tools': [], 'error': None}
        try:
            tools = await asyncio.wait_for(client.get_tools(server_name=name), timeout)
            item['reachable'] = True
            item['tools'] = [tool.name for tool in tools]
            if name == 'logistics' and 'query_logistics' in item['tools']:
                tool = next(tool for tool in tools if tool.name == 'query_logistics')
                probes = []
                for order in orders:
                    tracking_no = str(order.get('tracking_no') or '')
                    if not tracking_no:
                        continue
                    probe = {'order_id': str(order.get('order_id') or ''), 'tracking_no': tracking_no,
                             'order_status': order.get('status')}
                    try:
                        result = await asyncio.wait_for(tool.ainvoke({'tracking_no': tracking_no}), timeout)
                        payload = _tool_payload(result)
                        status_code = str(payload.get('status_code') or '')
                        probe.update({
                            'mcp_status': payload.get('status') or LOGISTICS_STATUS_LABELS.get(status_code),
                            'mcp_status_code': payload.get('status_code'),
                            'mcp_current_location': payload.get('current_location') or payload.get('current_city'),
                        })
                    except Exception as exc:  # noqa: BLE001 探测失败保留在报告里
                        probe.update({'error_type': type(exc).__name__, 'error': str(exc)[:500]})
                    probes.append(probe)
                item['order_probes'] = probes
        except Exception as exc:  # noqa: BLE001 单台不可达不能拖垮整份验收
            item.update({'error_type': type(exc).__name__, 'error': str(exc)[:500]})
        servers.append(item)
    return {'servers': servers}


async def drain_background_tasks(timeout: float = 2.0) -> None:
    """关闭事件循环前收拢摘要等后台任务，避免 aiosqlite 连接在循环关闭后回滚。"""
    current = asyncio.current_task()
    tasks = [task for task in asyncio.all_tasks() if task is not current and not task.done()]
    if not tasks:
        return
    _done, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def current_settings(live, output: Path, mcp_urls: dict[str, str] | None = None):
    """当前项目的业务库、检查点、资料目录都落到本次输出目录。"""
    update = {
        'database_url': f'sqlite+pysqlite:///{output / BUSINESS_DB}',
        'checkpoint_path': output / CHECKPOINT_DB,
        'knowledge_dir': output / 'knowledge',
        'rag_eval_dir': output / 'rag-eval',
        'flywheel_dir': output / 'flywheel',
    }
    if mcp_urls:
        update.update({
            'mcp_logistics_url': mcp_urls['logistics'],
            'mcp_aftersales_url': mcp_urls['aftersales'],
        })
    return live.model_copy(update=update)


def load_current_rows(source) -> list[dict]:
    from sqlalchemy import select
    from app.db.models import KnowledgeChunk

    with source.session() as session:
        return [
            {column.name: getattr(item, column.name) for column in KnowledgeChunk.__table__.columns}
            for item in session.scalars(select(KnowledgeChunk))
        ]


def insert_current_rows(database, rows: list[dict]) -> None:
    from app.db.models import KnowledgeChunk

    with database.session() as session:
        session.add_all(KnowledgeChunk(**row) for row in rows)
        session.commit()


def load_original_rows(snapshot_path: Path) -> list[dict]:
    payload = json.loads(Path(snapshot_path).read_text(encoding='utf-8'))
    return list(payload.get('knowledge_chunks') or [])


def filter_original_row(row: dict, columns: set[str]) -> dict:
    return {key: value for key, value in row.items() if key in columns}


def vectorized_count(rows: list[dict]) -> int:
    return sum(1 for row in rows if row.get('vectorize_status') == 'done' and row.get('vector_id'))


def interrupt_kind(pending) -> str:
    if not isinstance(pending, dict):
        return ''
    return str(pending.get('kind') or pending.get('type') or '')


def should_resume_order(case_id: str, pending) -> bool:
    """只自动续跑选单；D07/D09 的歧义和缺信息要保留给人工判断。"""
    return interrupt_kind(pending) == 'select_order' and case_id not in {'D07', 'D09'}


def not_applicable_reason(case_id: str) -> str:
    return OFFLINE_NOT_APPLICABLE if case_id == 'D14' else ORDER_NOT_APPLICABLE


def tool_events(events) -> list[dict]:
    return [
        {'event': name, 'name': data.get('name'), 'ok': data.get('ok'),
         'attempts': data.get('attempts')}
        for name, data in events
        if name in {'tool_start', 'tool_end'}
    ]


def tool_calls_from_messages(messages) -> list[dict]:
    calls: list[dict] = []
    for message in messages or []:
        for call in getattr(message, 'tool_calls', None) or []:
            if isinstance(call, dict):
                calls.append({'name': call.get('name'), 'args': call.get('args'), 'id': call.get('id')})
    return calls


def scenarios(orders: list[dict], case_ids: list[str] | None = None) -> list[tuple[str, list[str] | None]]:
    """同题按每个项目自己的订单事实选择相应阶段。"""
    before = next((str(x['order_id']) for x in orders if x['status'] in {'待付款', '已付款', '待发货'}), None)
    received = next((str(x['order_id']) for x in orders if x['status'] == '已签收'), None)
    items = [
        ('D01', ['订单 1001 的物流到哪了？', '它还能退吗？', '那物流呢？']),
        ('D02', [f'订单 {before} 不想要了，能退款吗？'] if before else None),
        ('D03', [f'订单 {received} 还能无理由退吗？', '我是昨天收到的，还没拆封。'] if received else None),
        ('D04', [f'订单 {received} 这件想换大一码，怎么操作？'] if received else None),
        ('D05', ['包裹运输途中破损怎么办？']),
        ('D06', ['介绍一下 MH-W20 自动饮水机', '它的滤芯能水洗吗？']),
        ('D07', ['介绍一下 MH-W20 饮水机', 'MH-W40 饮水机有什么不同？', '它可以水洗吗？']),
        ('D08', ['MH-W20 饮水机有什么规格，滤芯多久换一次？']),
        ('D09', ['帮我查物流']),
        ('D10', ['你好', '谢谢']),
        ('D11', ['我要投诉这次售后']),
        ('D12', ['请帮我建一个工单']),
        ('D13', ['积分兑换的滤芯支持免费上门安装吗？']),
        ('D14', None),
    ]
    if case_ids:
        wanted = set(case_ids)
        items = [item for item in items if item[0] in wanted]
    return items


def json_value(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    return str(value)


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=json_value) + '\n', encoding='utf-8')


def run_current(
    output: Path,
    *,
    case_ids: list[str] | None = None,
    mcp_urls: dict[str, str] | None = None,
    mcp_override: str = 'script-default',
    mcp_probe_fn=None,
    live_settings=None,
    source_database=None,
    app_factory=None,
    client_factory=None,
    orders_provider=None,
    parse_sse_fn=None,
) -> int:
    """当前项目：读在线知识，复制到独立 SQLite；业务库和检查点都不碰线上。"""
    from fastapi.testclient import TestClient
    from app.config import load_settings
    from app.db.base import Base
    from app.db.database import Database
    from app.factory import create_app
    from app.tools.business import list_customer_orders
    from tests.helpers import parse_sse

    live = live_settings or load_settings()
    build_app = app_factory or create_app
    make_client = client_factory or TestClient
    orders_fn = orders_provider or list_customer_orders
    parse_events = parse_sse_fn or parse_sse
    settings = current_settings(live, output, mcp_urls)
    used_urls = mcp_urls or {
        'logistics': settings.mcp_logistics_url,
        'aftersales': settings.mcp_aftersales_url,
    }
    configured = read_env_mcp_urls(ROOT / '.env')
    orders = orders_fn('guest')
    data_warnings = [warning for order in orders for warning in order_data_warnings(order)]
    try:
        probe = mcp_probe_fn(used_urls, orders) if mcp_probe_fn else asyncio.run(
            probe_mcp_servers(used_urls, orders)
        )
        if inspect.isawaitable(probe):
            probe = asyncio.run(probe)
        probe_error = None
    except Exception as exc:  # noqa: BLE001 探测失败要进报告，而不是让对话看起来正常
        probe = {'servers': []}
        probe_error = type(exc).__name__ + ': ' + str(exc)[:500]
    mcp = mcp_servers_report(used_urls, configured, probe, mcp_override)
    if probe_error:
        mcp['probe_error'] = probe_error
    report = {
        'project': 'current', 'model': settings.llm_model,
        'intent_backend': settings.intent_backend,
        'reasoning_effort': settings.llm_reasoning_effort,
        'database_url': settings.database_url,
        'checkpoint_path': str(settings.checkpoint_path),
        'output_dir': str(output),
        'milvus_uri': settings.milvus_uri,
        'collection': settings.milvus_collection,
        'knowledge_count': 0, 'knowledge_vectorized_count': 0,
        'orders': orders,
        'cases': case_ids or [f'D{i:02d}' for i in range(1, 15)],
        'mcp': mcp,
        'data_warnings': data_warnings,
        'failures': [],
        'safety': {'ticket_confirmed': False, 'refund_submitted': False,
                   'write_endpoints_called': []},
        'scenarios': [],
    }
    path = report_path(output)
    save(path, report)
    source = None
    try:
        source = source_database or Database(live.database_url)
        rows = load_current_rows(source)
        if not rows:
            raise RuntimeError('在线知识库为空，停止验收')
        report.update(knowledge_count=len(rows), knowledge_vectorized_count=vectorized_count(rows))
        save(path, report)
        app = build_app(settings)
        Base.metadata.create_all(app.state.database.engine)
        insert_current_rows(app.state.database, rows)
        with make_client(app) as client:
            for case_id, prompts in scenarios(orders, case_ids):
                item = {'id': case_id, 'status': '待人工判定', 'steps': [], 'resumes': []}
                report['scenarios'].append(item)
                if prompts is None:
                    item.update(status='不适用', reason=not_applicable_reason(case_id))
                    save(path, report)
                    print(f'{case_id}: 不适用', flush=True)
                    continue
                session_id = f'acceptance-{case_id}'
                for prompt in prompts:
                    start = time.monotonic()
                    pending = None
                    auto_resumed = False
                    step = None
                    captured = None
                    try:
                        with capture_selfcheck_failures() as captured:
                            response = client.post('/chat/stream', json={'session_id': session_id, 'message': prompt})
                            events = parse_events(response.text) if response.status_code == 200 else []
                            pending = next((data for name, data in events if name == 'interrupt'), None)
                            step = {'question': prompt, 'http_status': response.status_code,
                                    'events': events, 'interrupt': pending}
                            if response.status_code != 200:
                                item.update(status='运行失败', error=f'HTTP {response.status_code}')
                                item['steps'].append(step)
                                break
                            if any(name == 'error' for name, _ in events):
                                item.update(status='运行失败', error='SSE error 事件')
                                item['steps'].append(step)
                                break
                            if should_resume_order(case_id, pending):
                                choices = pending.get('orders') or []
                                if not choices:
                                    item.update(status='运行失败', error='选单中断没有订单')
                                    item['steps'].append(step)
                                    break
                                order_id = str(choices[0]['order_id'])
                                resume = client.post('/api/actions/resume', json={
                                    'session_id': session_id, 'order_id': order_id,
                                })
                                item['resumes'].append({
                                    'kind': 'select_order', 'order_id': order_id,
                                    'http_status': resume.status_code,
                                })
                                if resume.status_code != 200:
                                    item.update(status='运行失败', error=f'恢复选单 HTTP {resume.status_code}')
                                    item['steps'].append(step)
                                    break
                                resume_events = parse_events(resume.text)
                                events += resume_events
                                pending = next((data for name, data in resume_events if name == 'interrupt'), None)
                                auto_resumed = True
                                step['interrupt_after_resume'] = pending
                            snapshot = client.portal.call(
                                app.state.agent_runtime.graph.aget_state,
                                {'configurable': {'thread_id': session_id}},
                            )
                        state = snapshot.values or {}
                        trace = state.get('trace') or {}
                        messages = state.get('messages') or []
                        fact_checks = fact_checks_for_step(case_id, state.get('order_data'), trace, messages, prompt)
                        failures = detect_failures(trace, captured.records if captured else None)
                        step.update({
                            'seconds': round(time.monotonic() - start, 2),
                            'answer': state.get('final_answer') or ''.join(
                                str(data.get('content') or '') for name, data in events if name == 'token'
                            ),
                            'trace': trace,
                            'order_data': state.get('order_data'),
                            'messages': messages,
                            'sources': state.get('sources'),
                            'actions': state.get('action_suggestions'),
                            'evidence': state.get('retrieval_candidates'),
                            'retrieval_candidates': state.get('retrieval_candidates'),
                            'retrieval_diagnostics': state.get('retrieval_diagnostics'),
                            'tools': tool_events(events),
                            'agent_tools': trace.get('agent_tools') or [],
                            'fact_checks': fact_checks,
                            'failures': failures,
                        })
                        for warning in fact_checks['warnings']:
                            if warning not in report['data_warnings']:
                                report['data_warnings'].append(warning)
                        apply_failures(item, failures)
                        for failure in failures:
                            report['failures'].append({'case': case_id, 'step': len(item['steps']), **failure})
                        item['steps'].append(step)
                        if pending and (auto_resumed or not should_resume_order(case_id, pending)):
                            item['awaiting'] = interrupt_kind(pending)
                            break
                    except Exception as exc:
                        if step is not None:
                            item['steps'].append(step)
                        item.update(status='运行失败', error=type(exc).__name__ + ': ' + str(exc)[:300])
                        break
                    finally:
                        save(path, report)
                print(f'{case_id}: {item["status"]}', flush=True)
    except Exception as exc:
        report['fatal_error'] = type(exc).__name__ + ': ' + str(exc)[:500]
        finalize_comparability(report)
        save(path, report)
        return 1
    finally:
        if source is not None and source_database is None:
            source.engine.dispose()
    finalize_comparability(report)
    save(path, report)
    return int(any(item['status'] == '运行失败' for item in report['scenarios']))


async def run_original(
    output: Path,
    *,
    case_ids: list[str] | None = None,
    mcp_urls: dict[str, str] | None = None,
    mcp_override: str = 'script-default',
    mcp_probe_fn=None,
) -> int:
    """原项目：读迁移快照，连现有 Milvus；业务库和检查点落到本次输出目录。"""
    install_sqlite_bigint()
    from app.config import settings
    from app.db.base import Base, engine, async_session
    from app.db.models import KnowledgeChunk
    from app.graph import runtime
    from app.graph.nodes import resolve_answer
    from app.kb.milvus_client import COLLECTION
    from app.tools import registry
    from app.tools.business import list_user_orders, order_snapshot

    if mcp_urls:
        settings.mcp_logistics_url = mcp_urls['logistics']
        settings.mcp_aftersales_url = mcp_urls['aftersales']
        from app.tools import mcp_client
        mcp_client._client = None
    used_urls = mcp_urls or {
        'logistics': settings.mcp_logistics_url,
        'aftersales': settings.mcp_aftersales_url,
    }
    configured = read_env_mcp_urls(ORIGINAL / '.env')
    rows = load_original_rows(ROOT / 'data/original-project-20261029/mysql-data.json')
    raw_orders = list_user_orders('guest')
    orders = []
    for order in raw_orders:
        try:
            orders.append(order_snapshot(str(order['order_id'])))
        except Exception:  # noqa: BLE001 报告仍保留列表字段，单个补全失败不影响验收
            orders.append(order)
    data_warnings = [warning for order in orders for warning in order_data_warnings(order)]
    try:
        probe = mcp_probe_fn(used_urls, orders) if mcp_probe_fn else await probe_mcp_servers(used_urls, orders)
        if inspect.isawaitable(probe):
            probe = await probe
        probe_error = None
    except Exception as exc:  # noqa: BLE001 探测失败要进报告，而不是让对话看起来正常
        probe = {'servers': []}
        probe_error = type(exc).__name__ + ': ' + str(exc)[:500]
    mcp = mcp_servers_report(used_urls, configured, probe, mcp_override)
    if probe_error:
        mcp['probe_error'] = probe_error
    report = {
        'project': 'original', 'model': settings.chat_model,
        'intent_model': settings.intent_model or settings.chat_model,
        'reasoning_effort': settings.chat_reasoning_effort,
        'thinking': settings.chat_thinking,
        'database_url': settings.database_url,
        'checkpoint_path': settings.checkpointer_db_path,
        'output_dir': str(output),
        'milvus_uri': settings.milvus_uri,
        'collection': COLLECTION,
        'knowledge_count': len(rows),
        'knowledge_vectorized_count': vectorized_count(rows),
        'orders': orders,
        'cases': case_ids or [f'D{i:02d}' for i in range(1, 15)],
        'mcp': mcp,
        'data_warnings': data_warnings,
        'failures': [],
        'safety': {'ticket_confirmed': False, 'refund_submitted': False,
                   'write_endpoints_called': []},
        'scenarios': [],
    }
    path = report_path(output)
    save(path, report)
    try:
        if not rows:
            raise RuntimeError('原项目知识快照为空，停止验收')
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        allowed = {column.name for column in KnowledgeChunk.__table__.columns} - {'created_at', 'updated_at'}
        payloads = [filter_original_row(row, allowed) for row in rows]
        async with async_session() as session:
            session.add_all(KnowledgeChunk(**row) for row in payloads)
            await session.commit()
        registry.scan_builtin()
        await runtime.init_graph()
        for case_id, prompts in scenarios(orders, case_ids):
            item = {'id': case_id, 'status': '待人工判定', 'steps': [], 'resumes': []}
            report['scenarios'].append(item)
            if prompts is None:
                item.update(status='不适用', reason=not_applicable_reason(case_id))
                save(path, report)
                print(f'{case_id}: 不适用', flush=True)
                continue
            cid = None
            for prompt in prompts:
                start = time.monotonic()
                pending = None
                auto_resumed = False
                initial_pending = None
                captured = None
                try:
                    with capture_selfcheck_failures() as captured:
                        result = await runtime.run_turn('guest', prompt, cid)
                        cid = result['conversation_id']
                        pending = result.get('interrupt')
                        initial_pending = pending
                        if should_resume_order(case_id, pending):
                            choices = pending.get('orders') or []
                            if not choices:
                                item.update(status='运行失败', error='选单中断没有订单')
                                break
                            order_id = str(choices[0]['order_id'])
                            result = await runtime.resume_turn(cid, order_id)
                            pending = result.get('interrupt')
                            auto_resumed = True
                            item['resumes'].append({
                                'kind': 'select_order', 'order_id': order_id,
                                'interrupt_after': interrupt_kind(pending),
                            })
                    state = result['state']
                    trace = state.get('trace') or {}
                    messages = state.get('messages') or []
                    tool_calls = tool_calls_from_messages(messages)
                    trace_for_check = dict(trace)
                    trace_for_check['agent_tools'] = tool_calls
                    fact_checks = fact_checks_for_step(case_id, state.get('order_data'), trace_for_check, messages, prompt)
                    failures = detect_failures(trace, captured.records if captured else None)
                    item['steps'].append({
                        'question': prompt, 'seconds': round(time.monotonic() - start, 2),
                        'answer': resolve_answer(state),
                        'interrupt': initial_pending,
                        'interrupt_after_resume': pending if auto_resumed else None,
                        'trace': trace, 'order_data': state.get('order_data'),
                        'evidence': state.get('retrieved_snapshot'),
                        'sources': state.get('citations'),
                        'actions': state.get('suggested_actions'),
                        'tools': tool_calls,
                        'agent_tools': tool_calls,
                        'messages': messages,
                        'fact_checks': fact_checks,
                        'failures': failures,
                    })
                    for warning in fact_checks['warnings']:
                        if warning not in report['data_warnings']:
                            report['data_warnings'].append(warning)
                    apply_failures(item, failures)
                    for failure in failures:
                        report['failures'].append({'case': case_id, 'step': len(item['steps']), **failure})
                    if pending and (auto_resumed or not should_resume_order(case_id, pending)):
                        item['awaiting'] = interrupt_kind(pending)
                        break
                except Exception as exc:
                    item.update(status='运行失败', error=type(exc).__name__ + ': ' + str(exc)[:300])
                    break
                finally:
                    save(path, report)
            print(f'{case_id}: {item["status"]}', flush=True)
    except Exception as exc:
        report['fatal_error'] = type(exc).__name__ + ': ' + str(exc)[:500]
        finalize_comparability(report)
        save(path, report)
        return 1
    finally:
        try:
            await runtime.close_graph()
        finally:
            await drain_background_tasks()
            await engine.dispose()
    finalize_comparability(report)
    save(path, report)
    return int(any(item['status'] == '运行失败' for item in report['scenarios']))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="在独立业务库和检查点中运行两项目的客服对话验收。")
    parser.add_argument('--project', choices=['current', 'original'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--live', action='store_true', help='调用真实模型')
    parser.add_argument('--cases', help='只跑指定案例，例如 D01,D02,D08')
    parser.add_argument('--mcp-logistics-url', help='物流 MCP Server 地址；默认 8101')
    parser.add_argument('--mcp-aftersales-url', help='售后 MCP Server 地址；默认 8102')
    args = parser.parse_args(argv)
    if not args.live:
        parser.error('运行对话验收需要 --live')
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f'输出目录已存在，请换一个新目录: {output}')
    try:
        case_ids = parse_cases(args.cases)
    except ValueError as exc:
        parser.error(str(exc))
    mcp_urls = {
        'logistics': args.mcp_logistics_url or DEFAULT_MCP_LOGISTICS_URL,
        'aftersales': args.mcp_aftersales_url or DEFAULT_MCP_AFTERSALES_URL,
    }
    mcp_override = 'cli' if (args.mcp_logistics_url or args.mcp_aftersales_url) else 'script-default'
    output.mkdir(parents=True, exist_ok=False)
    for key in ('LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY', 'LANGFUSE_BASE_URL'):
        os.environ[key] = ''
    os.environ['MCP_LOGISTICS_URL'] = mcp_urls['logistics']
    os.environ['MCP_AFTERSALES_URL'] = mcp_urls['aftersales']
    if args.project == 'original':
        if not (ORIGINAL / 'app').is_dir():
            parser.error(f'找不到原项目目录: {ORIGINAL}')
        os.chdir(ORIGINAL)
        sys.path.insert(0, str(ORIGINAL))
        os.environ['DATABASE_URL'] = f'sqlite+aiosqlite:///{output / BUSINESS_DB}'
        os.environ['CHECKPOINTER_DB_PATH'] = str(output / CHECKPOINT_DB)
        return asyncio.run(run_original(
            output, case_ids=case_ids, mcp_urls=mcp_urls, mcp_override=mcp_override,
        ))
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    return run_current(output, case_ids=case_ids, mcp_urls=mcp_urls, mcp_override=mcp_override)


if __name__ == '__main__':
    raise SystemExit(main())
