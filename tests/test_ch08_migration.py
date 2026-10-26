"""迁移保留原会话，审计表不挂外键。"""
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text

from app.db.database import Database
from app.repositories.tool_audits import insert_tool_audit


def test_tool_audit_migration_and_standalone_write(tmp_path, monkeypatch):
    url = f'sqlite:///{tmp_path}/migration.sqlite'
    monkeypatch.setenv('DATABASE_URL', url)
    config = Config(str(Path(__file__).resolve().parents[1] / 'alembic.ini'))
    monkeypatch.setattr('logging.config.fileConfig', lambda *args, **kwargs: None)
    command.upgrade(config, '0003')
    command.stamp(config, '0006')
    command.upgrade(config, '0007')
    database = Database(url)
    with database.engine.begin() as connection:
        connection.execute(text("INSERT INTO conversations (id,user_id,status,created_at) VALUES ('legacy','guest','进行中',CURRENT_TIMESTAMP)"))
    command.upgrade(config, 'head')
    inspector = inspect(database.engine)
    assert inspector.get_foreign_keys('tool_audit_logs') == []
    assert {item['name'] for item in inspector.get_indexes('tool_audit_logs')} == {'idx_conversation_id', 'idx_tool_name', 'idx_status'}
    insert_tool_audit(database, conversation_id='nonexistent', tool_call_id='id', tool_name='test', tool_source='builtin',
                      arguments={'问题': '测试'}, result_summary='中文', status='权限拒绝', error_message='未确认', retry_count=0, duration_ms=0)
    with database.engine.connect() as connection:
        assert connection.execute(text('SELECT conversation_id FROM tool_audit_logs')).scalar_one() == 'nonexistent'
        assert connection.execute(text('SELECT id FROM conversations')).scalar_one() == 'legacy'
    command.downgrade(config, '0007')
    assert not inspect(database.engine).has_table('tool_audit_logs')
