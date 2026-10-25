"""增加三层上下文锚点与会话摘要表

Revision ID: 0007
Revises: 0006
"""

from alembic import context, op
import sqlalchemy as sa


revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # MySQL 的 DDL 失败后不会回滚已增加的列，重跑时接着完成剩余结构。
    bind = op.get_bind()
    inspector = None if context.is_offline_mode() else sa.inspect(bind)
    existing = (
        {column["name"] for column in inspector.get_columns("conversations")}
        if inspector is not None else set()
    )
    collation = "utf8mb4_unicode_ci"
    if inspector is not None and bind.dialect.name == "mysql":
        reference = next(
            column for column in inspector.get_columns("conversations")
            if column["name"] == "id"
        )
        collation = (
            getattr(reference["type"], "collation", None)
            or inspector.get_table_options("conversations").get("mysql_collate")
            or collation
        )
    reference_type = (
        sa.String(length=128, collation=collation)
        if bind.dialect.name == "mysql" else sa.String(length=128)
    )
    if "summary" not in existing:
        op.add_column(
            "conversations",
            sa.Column(
                "summary",
                sa.Text(),
                nullable=True,
                comment="最近几段会话摘要拼成的投影",
            ),
        )
    if "summary_upto_msg_id" not in existing:
        op.add_column(
            "conversations",
            sa.Column(
                "summary_upto_msg_id",
                sa.Integer(),
                nullable=True,
                comment="已进入摘要的最后一条消息 id",
            ),
        )
    if "layer1_from_msg_id" not in existing:
        op.add_column(
            "conversations",
            sa.Column(
                "layer1_from_msg_id",
                sa.Integer(),
                nullable=True,
                comment="层 1 起点前一条消息的 id",
            ),
        )
    if inspector is None or not inspector.has_table("conversation_summaries"):
        op.create_table(
            "conversation_summaries",
            sa.Column(
                "id",
                sa.Integer(),
                autoincrement=True,
                nullable=False,
                comment="摘要段主键",
            ),
            sa.Column(
                "conversation_id",
                reference_type,
                nullable=False,
                comment="所属会话 id",
            ),
            sa.Column("seq", sa.Integer(), nullable=False, comment="摘要段号"),
            sa.Column(
                "from_msg_id",
                sa.Integer(),
                nullable=False,
                comment="摘要覆盖范围的第一条消息 id",
            ),
            sa.Column(
                "upto_msg_id",
                sa.Integer(),
                nullable=False,
                comment="摘要覆盖范围的最后一条消息 id",
            ),
            sa.Column("content", sa.Text(), nullable=False, comment="摘要正文"),
            sa.Column(
                "created_at",
                sa.DateTime(),
                nullable=False,
                comment="创建时间",
            ),
            sa.ForeignKeyConstraint(
                ["conversation_id"], ["conversations.id"],
                name="fk_conversation_summaries_conversation",
            ),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "conversation_id", "seq", name="uq_conversation_summaries_seq"
            ),
            comment="只追加的会话摘要段",
            mysql_charset="utf8mb4",
            mysql_collate=collation,
        )
    indexes = (
        sa.inspect(bind).get_indexes("conversation_summaries")
        if inspector is not None else []
    )
    if not any(
        index["name"] == "ix_conversation_summaries_conversation_upto"
        for index in indexes
    ):
        op.create_index(
            "ix_conversation_summaries_conversation_upto",
            "conversation_summaries",
            ["conversation_id", "upto_msg_id"],
        )


def downgrade() -> None:
    op.drop_index(
        "ix_conversation_summaries_conversation_upto",
        table_name="conversation_summaries",
    )
    op.drop_table("conversation_summaries")
    op.drop_column("conversations", "layer1_from_msg_id")
    op.drop_column("conversations", "summary_upto_msg_id")
    op.drop_column("conversations", "summary")
