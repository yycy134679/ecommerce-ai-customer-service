"""增加三层上下文锚点与会话摘要表

Revision ID: 0007
Revises: 0006
"""

from alembic import op
import sqlalchemy as sa


revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column(
            "summary",
            sa.Text(),
            nullable=True,
            comment="最近几段会话摘要拼成的投影",
        ),
    )
    op.add_column(
        "conversations",
        sa.Column(
            "summary_upto_msg_id",
            sa.Integer(),
            nullable=True,
            comment="已进入摘要的最后一条消息 id",
        ),
    )
    op.add_column(
        "conversations",
        sa.Column(
            "layer1_from_msg_id",
            sa.Integer(),
            nullable=True,
            comment="层 1 起点前一条消息的 id",
        ),
    )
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
            sa.String(length=128),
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
            ["conversation_id"], ["conversations.id"], name="fk_conversation_summaries_conversation"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "conversation_id", "seq", name="uq_conversation_summaries_seq"
        ),
        comment="只追加的会话摘要段",
        mysql_charset="utf8mb4",
    )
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
