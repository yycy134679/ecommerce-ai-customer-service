"""复评只读取完整快照，失败不借用旧分数。"""
import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from scripts import rejudge_refusal as replay


def source(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, 'ROOT', tmp_path)
    root = tmp_path / 'data/rag-eval'
    root.mkdir(parents=True)
    cases = [{'id': str(i), 'query': '问题', 'points': [], 'should_refuse': True} for i in range(300)]
    run = {'status': 'completed', 'mode': 'end_to_end', 'completed': 1200, 'total': 1200, 'failed': 0,
           'generation_completed': 300, 'generation_failed': 0, 'snapshot': {'cases': cases, 'config': {}}}
    with sqlite3.connect(root / 'runs.sqlite') as db:
        db.execute('CREATE TABLE runs (id TEXT, payload TEXT)')
        db.execute('CREATE TABLE results (run_id TEXT, strategy TEXT, payload TEXT)')
        db.execute('INSERT INTO runs VALUES (?,?)', ('run', json.dumps(run)))
        for case in cases:
            row = {'id': case['id'], 'status': 'completed', 'generation': {'answer': '未知', 'sources': [], 'refused': True},
                   'judgment': {}, 'metrics': {'correct_refusal': 1}}
            db.execute('INSERT INTO results VALUES (?,?,?)', ('run', 'hybrid_rerank', json.dumps(row)))
    return root / 'runs.sqlite'


def test_source_read_only_and_rejects_missing_or_duplicate(tmp_path, monkeypatch):
    dbpath = source(tmp_path, monkeypatch)
    assert len(replay.read_source('run')[1]) == 300
    with sqlite3.connect(dbpath) as db:
        db.execute('UPDATE results SET payload=? WHERE rowid=1', (json.dumps({'id': '1'}),))
    with pytest.raises(ValueError, match='缺题'):
        replay.read_source('run')


def test_dry_run_no_model_or_output(tmp_path, monkeypatch, capsys):
    source(tmp_path, monkeypatch)
    monkeypatch.setattr(replay, 'build_chat_model', lambda _: pytest.fail('预览不调用模型'))
    output = tmp_path / 'output'
    monkeypatch.setattr('sys.argv', ['rejudge_refusal', '--source-run', 'run', '--output-dir', str(output), '--dry-run'])
    assert replay.main() == 0 and not output.exists()
    assert '裁判调用 300 次' in capsys.readouterr().out


def test_timeout_is_failure_without_new_score(monkeypatch):
    monkeypatch.setattr(replay, 'build_chat_model', lambda _: object())
    async def timeout(*args):
        raise TimeoutError()
    monkeypatch.setattr(replay, 'model_step', timeout)
    row = {'generation': {'answer': '未知', 'sources': [], 'refused': True}, 'metrics': {'correct_refusal': 1}, 'judgment': {}}
    result = asyncio.run(replay.replay([{'id': 'a'}], {'a': row}, SimpleNamespace()))[0]
    assert result['status'] == 'failed' and result['error'] == 'TimeoutError' and 'new_metrics' not in result
