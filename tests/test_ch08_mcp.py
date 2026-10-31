"""真实 SDK、适配器和独立进程的 Streamable HTTP 集成。"""
import asyncio
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from fastapi.testclient import TestClient

from app.tools.business import query_order
from app.tools.executor import execute_tool, ToolContext
from app.tools.mcp_client import MCPDiscovery
from tests.fakes import FakeChatModel
from tests.helpers import parse_sse
from tests.test_ch08_tools import audits

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@contextmanager
def server(tmp_path, module, port, *, extra=False, delay=0):
    # 扩展只写入临时 Server，不给生产工具增加演示参数或开关。
    code = f'from {module} import mcp\n'
    if extra:
        code += '@mcp.tool()\ndef query_delivery_eta(tracking_no: str) -> dict:\n    """查询演示预计送达时间。"""\n    return {"estimated_delivery": "明天", "tracking_no": tracking_no}\n'
    code += 'mcp.run(transport="streamable-http")\n'
    env = {**os.environ, 'MCP_PORT': str(port), 'MOCK_DELAY_SECONDS': str(delay)}
    log = (tmp_path / f'{port}.log').open('ab')
    process = subprocess.Popen([sys.executable, '-c', code], cwd=ROOT, env=env, stdout=log, stderr=log)
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise AssertionError((tmp_path / f'{port}.log').read_text())
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=.1):
                    break
            except OSError:
                time.sleep(.05)
        else:
            raise AssertionError('MCP 启动超时')
        yield
    finally:
        process.terminate()
        process.wait(timeout=10)
        log.close()


def test_servers_chat_and_dynamic_rediscovery(make_app, tmp_path):
    logistics_port, aftersales_port = free_port(), free_port()
    tracking = query_order.invoke({'order_id': '1001'})['tracking_no']
    model = FakeChatModel(structured_args={'intent': '物流', 'confidence': .99}, turns=[
        {'tool_calls': [{'id': 'order', 'name': 'query_order', 'args': {'order_id': '1001'}}]},
        {'tool_calls': [{'id': 'logistics', 'name': 'query_logistics', 'args': {'tracking_no': tracking}}]},
        {'text': '包裹正在运输中。'},
        {'tool_calls': [{'id': 'eta', 'name': 'query_delivery_eta', 'args': {'tracking_no': tracking}}]},
        {'text': '预计明天送达。'},
    ])
    app = make_app(model, mcp_logistics_url=f'http://127.0.0.1:{logistics_port}/mcp',
                   mcp_aftersales_url=f'http://127.0.0.1:{aftersales_port}/mcp')
    app.state.tool_registry.discover = MCPDiscovery(app.state.settings).fetch
    with server(tmp_path, 'mcp_servers.aftersales', aftersales_port):
        with TestClient(app) as client:
            with server(tmp_path, 'mcp_servers.logistics', logistics_port):
                result = client.post('/chat/stream', json={'session_id': 'mcp', 'message': '订单1001的物流到哪了'})
                assert parse_sse(result.text)[-1][0] == 'done', result.text
                registry = client.portal.call(app.state.tool_registry.refreshed)
                assert registry.get('query_logistics').source == 'mcp'
                assert registry.get('query_delivery_eta') is None
                # 徽标标签使用短标题，工具说明只交给模型。
                assert {name: registry.label(name) for name in ('query_logistics', 'query_warranty', 'query_return_status')} == {
                    'query_logistics': '查物流', 'query_warranty': '查保修', 'query_return_status': '查退货进度'}
                start = next(data for event, data in parse_sse(result.text)
                             if event == 'tool_start' and data['name'] == 'query_logistics')
                assert start['label'] == '查物流'
                for name in ('query_warranty', 'query_return_status'):
                    spec = registry.get(name)
                    assert spec.description and spec.json_schema['properties']
                    outcome = client.portal.call(execute_tool, registry, {'id': name, 'name': name, 'args': {'order_id': '1001'}},
                                                 ToolContext(app.state.database, 'mcp'), 3, 0)
                    assert outcome.ok and outcome.data['order_id'] == '1001'
                row = next(row for row in audits(app) if row.tool_name == 'query_logistics')
                assert row.mcp_server == 'logistics' and '已揽件' in row.result_summary
                assert '"status_code"' not in row.result_summary
            # 只重启 Server；TestClient 与应用运行时保持原实例。
            with server(tmp_path, 'mcp_servers.logistics', logistics_port, extra=True):
                result = client.post('/chat/stream', json={'session_id': 'mcp', 'message': '预计什么时候送达'})
                assert parse_sse(result.text)[-1][0] == 'done'
                assert 'query_delivery_eta' in model.bind_calls[-1]['names']
                assert next(row for row in audits(app) if row.tool_name == 'query_delivery_eta').status == '成功'
                # 没有短标题的新工具退回工具名，不显示整段说明。
                start = next(data for event, data in parse_sse(result.text) if event == 'tool_start')
                assert start['label'] == 'query_delivery_eta'


def test_logistics_environment_delay_timeout_is_audited(make_app, tmp_path):
    port = free_port()
    app = make_app(FakeChatModel(), mcp_logistics_url=f'http://127.0.0.1:{port}/mcp', mcp_aftersales_url='', mcp_tool_timeout_seconds=.15)
    discovery = MCPDiscovery(app.state.settings)
    with server(tmp_path, 'mcp_servers.logistics', port, delay=.5):
        async def run():
            # 发现有独立预算，避免把握手启动成本误当作工具执行超时。
            discovery.timeout = 3
            specs = await discovery.fetch()
            from dataclasses import replace
            from app.tools.registry import ToolRegistry
            registry = ToolRegistry([replace(spec, timeout=.05) for spec in specs])
            return await execute_tool(registry, {'id': 'mcp-timeout', 'name': 'query_logistics',
                         'args': {'tracking_no': query_order.invoke({'order_id': '1001'})['tracking_no']}},
                         ToolContext(app.state.database, None), 1, 1)
        result = asyncio.run(run())
    assert result.status == '超时', result
    row = audits(app)[0]
    assert row.mcp_server == 'logistics' and row.retry_count == 1 and row.duration_ms > 0
