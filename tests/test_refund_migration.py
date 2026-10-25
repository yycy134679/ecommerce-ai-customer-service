"""在临时库验证加列升级与旧工单兼容。"""
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text

from app.db.database import Database
from app.repositories.conversations import ensure_conversation
from app.repositories.tickets import create_ticket


def test_ticket_order_migration_preserves_old_rows_and_existing_callers(tmp_path, monkeypatch):
    url = f'sqlite+pysqlite:///{tmp_path}/migration.sqlite'
    monkeypatch.setenv('DATABASE_URL', url)
    config = Config(str(Path(__file__).resolve().parents[1] / 'alembic.ini'))
    command.upgrade(config, '0003')
    command.stamp(config, '0005')
    database = Database(url)
    ensure_conversation(database, 'legacy')
    with database.engine.begin() as connection:
        connection.execute(text("INSERT INTO tickets (ticket_no, conversation_id, description, ticket_type, status, created_at) "
                                "VALUES ('TKOLD', 'legacy', '原始描述', '投诉', '待处理', CURRENT_TIMESTAMP)"))
    command.upgrade(config, 'head')
    with database.engine.connect() as connection:
        row = connection.execute(text("SELECT description, ticket_type, order_id FROM tickets WHERE ticket_no='TKOLD'")).one()
        assert tuple(row) == ('原始描述', '投诉', None)
    ticket = create_ticket(database, 'legacy', '普通工单仍可使用', '咨询')
    with database.engine.connect() as connection:
        assert connection.execute(text('SELECT order_id FROM tickets WHERE ticket_no=:number'), {'number': ticket['ticket_no']}).scalar() is None
    command.downgrade(config, '0005')
    assert 'order_id' not in {column['name'] for column in inspect(database.engine).get_columns('tickets')}
    with database.engine.connect() as connection:
        assert connection.execute(text('SELECT COUNT(*) FROM tickets')).scalar() == 2
