"""新增无外键工具审计表。

Revision ID: 0008
Revises: 0007
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "tool_audit_logs",
        sa.Column("id", sa.BigInteger().with_variant(mysql.BIGINT(unsigned=True), "mysql").with_variant(sa.Integer(), "sqlite"), primary_key=True, autoincrement=True, comment="审计主键"),
        sa.Column("conversation_id", sa.String(128), nullable=True, comment="所属会话，无上下文为 NULL"),
        sa.Column("tool_call_id", sa.String(64), nullable=True, comment="模型申请单 id"),
        sa.Column("tool_name", sa.String(128), nullable=False, comment="工具名"),
        sa.Column("tool_source", sa.Enum("builtin", "mcp"), nullable=False, comment="工具来源"),
        sa.Column("mcp_server", sa.String(64), nullable=True, comment="来源 MCP Server 名"),
        sa.Column("arguments", sa.JSON(), nullable=True, comment="调用参数"),
        sa.Column("result_summary", sa.Text(), nullable=True, comment="返回结果摘要"),
        sa.Column("status", sa.Enum("成功", "失败", "超时", "校验拦下", "权限拒绝"), nullable=False, comment="本次调用结局"),
        sa.Column("error_message", sa.String(512), nullable=True, comment="失败或拦截原因"),
        sa.Column("retry_count", sa.Integer().with_variant(mysql.TINYINT(unsigned=True), "mysql"), nullable=False, server_default="0", comment="实际重试次数"),
        sa.Column("duration_ms", sa.Integer().with_variant(mysql.INTEGER(unsigned=True), "mysql"), nullable=True, comment="耗时毫秒"),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp(), comment="调用时间"),
        mysql_engine="InnoDB", mysql_charset="utf8mb4", comment="工具调用审计留痕",
    )
    for name in ("conversation_id", "tool_name", "status"):
        op.create_index("idx_" + name, "tool_audit_logs", [name])


def downgrade():
    op.drop_table("tool_audit_logs")
