from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from pydantic import BaseModel
from sqlalchemy import BigInteger, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.config import Settings
from app.db.base import Base
from app.db.database import Database
from app.db.models import KnowledgeChunk
from app.knowledge.text import content_hash
from scripts.acceptance_dialogue import (
    BUSINESS_DB,
    CHECKPOINT_DB,
    capture_selfcheck_failures,
    current_settings,
    detect_failures,
    filter_original_row,
    install_sqlite_bigint,
    load_current_rows,
    load_original_rows,
    mcp_servers_report,
    not_applicable_reason,
    parse_cases,
    read_env_mcp_urls,
    report_path,
    run_current,
    save,
    scenarios,
    should_resume_order,
    vectorized_count,
)
from tests.helpers import parse_sse


def live_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_base_url='http://llm.test/v1', llm_api_key='test-key', llm_model='test-model',
        embedding_api_key='test-embedding-key',
        database_url=f'sqlite+pysqlite:///{tmp_path}/source.sqlite',
        checkpoint_path=tmp_path / 'live-checkpoints.sqlite',
        knowledge_dir=tmp_path / 'live-knowledge',
        flywheel_dir=tmp_path / 'live-flywheel',
        milvus_uri='http://127.0.0.1:19530', milvus_collection='knowledge_hybrid_v1',
    )


def source_database(tmp_path: Path) -> Database:
    database = Database(f'sqlite+pysqlite:///{tmp_path}/source.sqlite')
    Base.metadata.create_all(database.engine)
    with database.session() as session:
        session.add(KnowledgeChunk(
            category='退款', questions='退款多久到账？', answer='1 到 3 个工作日。',
            content_hash=content_hash('退款', '退款多久到账？', '1 到 3 个工作日。'),
            section_path='退款 > 到账', content_type='faq', is_key_clause=False,
            vector_id='1', vectorize_status='done',
        ))
        session.commit()
    return database


def answer_sse(text: str = 'ok') -> str:
    return (f'event: token\ndata: {json.dumps({"content": text}, ensure_ascii=False)}\n\n'
            'event: done\ndata: {}\n\n')


def interrupt_sse(kind: str, **payload) -> str:
    data = {'kind': kind, **payload}
    return f'event: interrupt\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


class FakeResponse:
    def __init__(self, status_code: int = 200, text: str = '') -> None:
        self.status_code = status_code
        self.text = text


class FakePortal:
    def __init__(self, values=None) -> None:
        self.values = values or {
            'final_answer': 'ok', 'trace': {}, 'order_data': {},
            'messages': [], 'sources': [], 'action_suggestions': [],
            'retrieval_candidates': [], 'retrieval_diagnostics': {},
        }

    def call(self, _fn, _config):
        return SimpleNamespace(values=self.values)


class FakeClient:
    def __init__(self, _app, portal_values=None) -> None:
        self.portal = FakePortal(portal_values)
        self.calls: list[tuple[str, dict]] = []
        self.resume_calls: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def post(self, url: str, json: dict):
        self.calls.append((url, json))
        if url == '/api/actions/resume':
            self.resume_calls.append(json)
            return FakeResponse(text=answer_sse())
        message = str(json.get('message') or '')
        if message == '请帮我建一个工单':
            return FakeResponse(text=interrupt_sse('confirm_ticket', confirmation_id='c1'))
        if message == '帮我查物流' or message == '它可以水洗吗？' or '不想要了' in message:
            return FakeResponse(text=interrupt_sse('select_order', orders=[{'order_id': '9001'}]))
        return FakeResponse(text=answer_sse())


def fake_mcp_probe(_urls, _orders):
    return {
        'servers': [
            {'name': 'logistics', 'url': _urls['logistics'], 'reachable': True,
             'tools': ['query_logistics'], 'order_probes': []},
            {'name': 'aftersales', 'url': _urls['aftersales'], 'reachable': True,
             'tools': ['query_warranty', 'query_return_status'], 'order_probes': []},
        ]
    }


def test_scenarios_cover_d01_to_d14_and_choose_orders_by_status():
    items = scenarios([
        {'order_id': '9001', 'status': '待发货'},
        {'order_id': '9002', 'status': '已签收'},
    ])

    assert [case_id for case_id, _ in items] == [f'D{i:02d}' for i in range(1, 15)]
    prompts = dict(items)
    assert prompts['D14'] is None
    assert '9001' in prompts['D02'][0]
    assert '9002' in prompts['D03'][0] and '9002' in prompts['D04'][0]
    assert all(value is not None for case_id, value in prompts.items() if case_id != 'D14')


def test_resume_only_order_selection_and_leave_ambiguous_cases_to_manual_review():
    selection = {'kind': 'select_order', 'orders': [{'order_id': '9001'}]}
    assert should_resume_order('D02', selection)
    assert not should_resume_order('D07', selection)
    assert not should_resume_order('D09', selection)
    assert not should_resume_order('D12', {'kind': 'confirm_ticket'})
    assert not should_resume_order('D02', None)
    assert '离线' in not_applicable_reason('D14')
    assert '订单状态' in not_applicable_reason('D03')


def test_current_settings_use_fresh_sqlite_checkpoint_and_material_dirs(tmp_path):
    live = live_settings(tmp_path)
    output = tmp_path / 'run'
    output.mkdir()

    settings = current_settings(live, output)

    assert settings.database_url.endswith(f'/{BUSINESS_DB}')
    assert str(output) in settings.database_url
    assert settings.checkpoint_path == output / CHECKPOINT_DB
    assert settings.knowledge_dir == output / 'knowledge'
    assert settings.flywheel_dir == output / 'flywheel'
    assert settings.database_url != live.database_url
    assert report_path(output) == output / 'report.json'


def test_current_knowledge_copy_reads_source_without_writing_it(tmp_path):
    source = source_database(tmp_path)
    rows = load_current_rows(source)
    with source.session() as session:
        before = session.scalar(select(func.count()).select_from(KnowledgeChunk))

    target = Database(f'sqlite+pysqlite:///{tmp_path}/isolated.sqlite')
    Base.metadata.create_all(target.engine)
    from scripts.acceptance_dialogue import insert_current_rows
    insert_current_rows(target, rows)

    with source.session() as session:
        after = session.scalar(select(func.count()).select_from(KnowledgeChunk))
    with target.session() as session:
        copied = session.scalar(select(func.count()).select_from(KnowledgeChunk))
    assert before == after == 1
    assert copied == 1
    assert rows[0]['questions'] == '退款多久到账？'
    assert vectorized_count(rows) == 1


def test_original_snapshot_rows_are_loaded_and_filtered_for_sqlite():
    root = Path(__file__).resolve().parents[1]
    snapshot = root / 'data/original-project-20261029/mysql-data.json'
    if not snapshot.exists():
        pytest.skip("本机原项目快照未安装")
    rows = load_original_rows(snapshot)

    assert len(rows) == 52
    assert vectorized_count(rows) == 52
    columns = {'id', 'category', 'questions', 'answer', 'vector_id', 'vectorize_status'}
    filtered = filter_original_row(rows[0], columns)
    assert filtered['id'] == 1
    assert 'created_at' not in filtered and 'updated_at' not in filtered


def test_sqlite_bigint_primary_key_autoincrements(tmp_path):
    install_sqlite_bigint()

    class LocalBase(DeclarativeBase):
        pass

    class Row(LocalBase):
        __tablename__ = 'acceptance_bigint_rows'
        id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
        name: Mapped[str] = mapped_column(String(20))

    engine = create_engine(f'sqlite+pysqlite:///{tmp_path}/bigint.sqlite')
    LocalBase.metadata.create_all(engine)
    with Session(engine) as session:
        first = Row(name='一')
        second = Row(name='二')
        session.add_all([first, second])
        session.commit()
        assert (first.id, second.id) == (1, 2)


def test_save_serializes_messages_datetime_and_chinese(tmp_path):
    class Item(BaseModel):
        text: str

    path = tmp_path / 'report.json'
    save(path, {
        'message': AIMessage(content='你好', tool_calls=[
            {'name': 'query_order', 'args': {'order_id': '1001'}, 'id': 'call-1'}
        ]),
        'when': datetime(2026, 10, 29, 12, 30),
        'item': Item(text='中文保留'),
    })

    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['message']['content'] == '你好'
    assert payload['message']['tool_calls'][0]['name'] == 'query_order'
    assert payload['when'].startswith('2026-10-29T12:30')
    assert payload['item']['text'] == '中文保留'


def test_run_current_uses_isolated_app_and_records_all_cases_without_writes(tmp_path):
    live = live_settings(tmp_path)
    source = source_database(tmp_path)
    output = tmp_path / 'run'
    output.mkdir()
    clients: list[FakeClient] = []

    def app_factory(settings):
        database = Database(settings.database_url)
        graph = SimpleNamespace(aget_state=lambda _config: None)
        return SimpleNamespace(state=SimpleNamespace(
            database=database, settings=settings,
            agent_runtime=SimpleNamespace(graph=graph),
        ))

    def client_factory(app):
        client = FakeClient(app)
        clients.append(client)
        return client

    code = run_current(
        output,
        mcp_probe_fn=fake_mcp_probe,
        live_settings=live,
        source_database=source,
        app_factory=app_factory,
        client_factory=client_factory,
        orders_provider=lambda _user: [
            {'order_id': '9001', 'status': '待发货'},
            {'order_id': '9002', 'status': '已签收'},
        ],
        parse_sse_fn=parse_sse,
    )

    report = json.loads(report_path(output).read_text(encoding='utf-8'))
    by_id = {item['id']: item for item in report['scenarios']}
    assert code == 0
    assert [item['id'] for item in report['scenarios']] == [f'D{i:02d}' for i in range(1, 15)]
    assert by_id['D14']['status'] == '不适用'
    assert '离线' in by_id['D14']['reason']
    assert by_id['D12']['awaiting'] == 'confirm_ticket'
    assert by_id['D12']['steps'][0]['interrupt']['kind'] == 'confirm_ticket'
    assert by_id['D07']['awaiting'] == 'select_order' and by_id['D07']['resumes'] == []
    assert by_id['D09']['awaiting'] == 'select_order' and by_id['D09']['resumes'] == []
    assert by_id['D02']['resumes'][0]['order_id'] == '9001'
    assert by_id['D02']['steps'][0]['interrupt_after_resume'] is None
    assert all('confirmed' not in call for call in clients[0].resume_calls)
    assert all('/create-ticket' not in url and '/create-refund' not in url
               for url, _ in clients[0].calls)
    assert report['safety'] == {
        'ticket_confirmed': False, 'refund_submitted': False,
        'write_endpoints_called': [],
    }
    assert report['database_url'].endswith(f'/{BUSINESS_DB}')
    assert report['checkpoint_path'].endswith(f'/{CHECKPOINT_DB}')
    assert report['knowledge_count'] == 1 and report['knowledge_vectorized_count'] == 1
    assert by_id['D01']['steps'][0]['tools'] == []
    assert by_id['D01']['steps'][0]['evidence'] == []
    assert by_id['D01']['steps'][0]['sources'] == []
    assert by_id['D01']['steps'][0]['actions'] == []
    assert by_id['D01']['steps'][0]['answer'] == 'ok'

    isolated = Database(report['database_url'])
    with isolated.session() as session:
        assert session.scalar(select(func.count()).select_from(KnowledgeChunk)) == 1
    with source.session() as session:
        assert session.scalar(select(func.count()).select_from(KnowledgeChunk)) == 1


def test_run_current_records_empty_knowledge_as_fatal_failure(tmp_path):
    live = live_settings(tmp_path)
    empty = Database(f'sqlite+pysqlite:///{tmp_path}/empty.sqlite')
    Base.metadata.create_all(empty.engine)
    output = tmp_path / 'run'
    output.mkdir()

    code = run_current(
        output,
        mcp_probe_fn=fake_mcp_probe,
        live_settings=live,
        source_database=empty,
        app_factory=lambda _settings: None,
        client_factory=lambda _app: None,
        orders_provider=lambda _user: [{'order_id': '9001', 'status': '待发货'}],
        parse_sse_fn=parse_sse,
    )

    report = json.loads(report_path(output).read_text(encoding='utf-8'))
    assert code == 1
    assert '在线知识库为空' in report['fatal_error']
    assert report['scenarios'] == []


def test_read_env_mcp_urls_uses_last_duplicate_value(tmp_path):
    env = tmp_path / '.env'
    env.write_text(
        'MCP_LOGISTICS_URL=http://127.0.0.1:8101/mcp\n'
        'MCP_AFTERSALES_URL=http://127.0.0.1:8102/mcp\n'
        'MCP_LOGISTICS_URL=http://127.0.0.1:8201/mcp\n'
        'MCP_AFTERSALES_URL=http://127.0.0.1:8202/mcp\n',
        encoding='utf-8',
    )

    assert read_env_mcp_urls(env) == {
        'logistics': 'http://127.0.0.1:8201/mcp',
        'aftersales': 'http://127.0.0.1:8202/mcp',
    }


def test_parse_cases_accepts_subset_and_rejects_out_of_range():
    assert parse_cases('D1, D12,D12') == ['D01', 'D12']
    assert parse_cases(None) is None
    with pytest.raises(ValueError, match='D15'):
        parse_cases('D15')
    with pytest.raises(ValueError, match='无效案例号'):
        parse_cases('refund')


def test_mcp_report_exposes_env_mismatch_and_order_fact_conflict():
    report = mcp_servers_report(
        {'logistics': 'http://127.0.0.1:18111/mcp',
         'aftersales': 'http://127.0.0.1:18112/mcp'},
        {'logistics': 'http://127.0.0.1:8201/mcp',
         'aftersales': 'http://127.0.0.1:8202/mcp'},
        {'servers': [
            {'name': 'logistics', 'reachable': True, 'tools': ['query_logistics'],
             'order_probes': [{'order_id': '1001', 'order_status': '已付款',
                               'mcp_status': '运输中', 'tracking_no': 'SF213502378238'}]},
            {'name': 'aftersales', 'reachable': True,
             'tools': ['query_warranty', 'query_return_status']},
        ]},
        'cli',
    )

    assert report['override'] == 'cli'
    assert any('8201' in warning and '18111' in warning for warning in report['warnings'])
    assert any('状态为“已付款”' in warning and '运输中' in warning for warning in report['warnings'])


def test_detect_failures_preserves_output_parser_exception():
    with capture_selfcheck_failures() as captured:
        try:
            raise OutputParserException('模型返回 mcp__Check，预期 _Check')
        except OutputParserException:
            logging.getLogger('app.core.selfcheck').warning('证据自评失败', exc_info=True)

    failures = detect_failures({'self_check': '证据自评失败'}, captured.records)

    assert any(item['type'] == 'self_check_exception'
               and item['exception_type'] == 'OutputParserException'
               and 'mcp__Check' in (item['exception'] or '') for item in failures)
    assert any(item['type'] == 'self_check_fallback' for item in failures)


def test_run_current_records_mcp_order_fact_check_and_selfcheck_failure(tmp_path):
    live = live_settings(tmp_path)
    source = source_database(tmp_path)
    output = tmp_path / 'run'
    output.mkdir()
    portal_values = {
        'final_answer': '订单 1001 已付款。',
        'trace': {
            'agent_tools': [{'name': 'query_order', 'ok': True}],
            'evidence_gate': {'self_check': {'outcome': 'error',
                                             'error_type': 'OutputParserException'}},
        },
        'order_data': {'order_id': '1001', 'status': '已付款',
                       'tracking_no': 'SF213502378238'},
        'messages': [], 'sources': [], 'action_suggestions': [],
        'retrieval_candidates': [], 'retrieval_diagnostics': {},
    }

    def app_factory(settings):
        database = Database(settings.database_url)
        return SimpleNamespace(state=SimpleNamespace(
            database=database, settings=settings,
            agent_runtime=SimpleNamespace(graph=SimpleNamespace(
                aget_state=lambda _config: None,
            )),
        ))

    def probe(_urls, _orders):
        return {
            'servers': [
                {'name': 'logistics', 'reachable': True, 'tools': ['query_logistics'],
                 'order_probes': [{'order_id': '1001', 'order_status': '已付款',
                                   'tracking_no': 'SF213502378238', 'mcp_status': '运输中'}]},
                {'name': 'aftersales', 'reachable': True,
                 'tools': ['query_warranty', 'query_return_status']},
            ]
        }

    code = run_current(
        output,
        case_ids=['D01'],
        mcp_probe_fn=probe,
        live_settings=live,
        source_database=source,
        app_factory=app_factory,
        client_factory=lambda app: FakeClient(app, portal_values),
        orders_provider=lambda _user: [{'order_id': '1001', 'status': '已付款',
                                        'tracking_no': 'SF213502378238'}],
        parse_sse_fn=parse_sse,
    )

    report = json.loads(report_path(output).read_text(encoding='utf-8'))
    step = report['scenarios'][0]['steps'][0]
    assert code == 1
    assert report['scenarios'][0]['status'] == '运行失败'
    assert report['comparability']['status'] == '含失败，需人工复核'
    assert any('已付款' in warning and '物流单号' in warning for warning in report['data_warnings'])
    assert any('未调用 query_logistics' in warning for warning in step['fact_checks']['warnings'])
    assert any('MCP 物流返回' in warning for warning in report['mcp']['warnings'])
    assert any(item['type'] == 'self_check_error' for item in report['failures'])
    assert report['safety'] == {
        'ticket_confirmed': False, 'refund_submitted': False,
        'write_endpoints_called': [],
    }


def test_run_current_can_run_only_requested_cases_and_stops_at_ticket_confirmation(tmp_path):
    live = live_settings(tmp_path)
    source = source_database(tmp_path)
    output = tmp_path / 'run'
    output.mkdir()
    clients: list[FakeClient] = []

    def app_factory(settings):
        database = Database(settings.database_url)
        return SimpleNamespace(state=SimpleNamespace(
            database=database, settings=settings,
            agent_runtime=SimpleNamespace(graph=SimpleNamespace(
                aget_state=lambda _config: None,
            )),
        ))

    def client_factory(app):
        client = FakeClient(app)
        clients.append(client)
        return client

    code = run_current(
        output,
        case_ids=['D01', 'D12'],
        mcp_probe_fn=fake_mcp_probe,
        live_settings=live,
        source_database=source,
        app_factory=app_factory,
        client_factory=client_factory,
        orders_provider=lambda _user: [{'order_id': '9001', 'status': '待发货'}],
        parse_sse_fn=parse_sse,
    )

    report = json.loads(report_path(output).read_text(encoding='utf-8'))
    assert code == 0
    assert report['cases'] == ['D01', 'D12']
    assert [item['id'] for item in report['scenarios']] == ['D01', 'D12']
    assert report['scenarios'][1]['awaiting'] == 'confirm_ticket'
    assert clients[0].resume_calls == []
    assert all('/create-ticket' not in url and '/create-refund' not in url
               for url, _ in clients[0].calls)


def test_main_requires_live_and_refuses_to_overwrite_a_report(tmp_path):
    from scripts.acceptance_dialogue import main

    output = tmp_path / 'run'
    with pytest.raises(SystemExit):
        main(['--project', 'current', '--output-dir', str(output)])
    output.mkdir()
    with pytest.raises(SystemExit):
        main(['--project', 'current', '--output-dir', str(output), '--live'])
