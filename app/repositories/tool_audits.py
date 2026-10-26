from ..db.models import ToolAuditLog


def insert_tool_audit(database, **values):
    """独立事务保存一次逻辑调用；由执行引擎隔离存储失败。"""
    with database.session() as session:
        session.add(ToolAuditLog(**values))
        session.commit()
