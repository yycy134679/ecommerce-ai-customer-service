"""可观测性、飞轮队列与稳定轮次快照。

Revision ID: 0009
Revises: 0008
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

revision = "0009"
down_revision = "0008"
branch_labels = depends_on = None


def big_id():
    return (
        sa.BigInteger()
        .with_variant(mysql.BIGINT(unsigned=True), "mysql")
        .with_variant(sa.Integer(), "sqlite")
    )


def upgrade():
    bind = op.get_bind()
    op.create_table(
        "review_queue",
        sa.Column("id", big_id(), primary_key=True, autoincrement=True),
        sa.Column("normalized_question", sa.String(512), nullable=False),
        sa.Column("ai_suggested_answer", sa.Text()),
        sa.Column(
            "occurrence_count",
            sa.Integer().with_variant(mysql.INTEGER(unsigned=True), "mysql"),
            nullable=False,
            server_default="1",
        ),
        sa.Column(
            "review_status",
            sa.Enum("待审", "通过", "驳回"),
            nullable=False,
            server_default="待审",
        ),
        sa.Column("approved_answer", sa.Text()),
        sa.Column(
            "created_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.current_timestamp(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP")
            if bind.dialect.name == "mysql"
            else sa.func.current_timestamp(),
        ),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_index("ix_review_queue_review_status", "review_queue", ["review_status"])
    op.create_table(
        "eval_runs",
        sa.Column("id", big_id(), primary_key=True, autoincrement=True),
        sa.Column(
            "triggered_by",
            sa.Enum("定时", "手动"),
            nullable=False,
            server_default="定时",
        ),
        sa.Column(
            "dataset_size",
            sa.Integer().with_variant(mysql.INTEGER(unsigned=True), "mysql"),
            nullable=False,
        ),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.current_timestamp(),
        ),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_index("ix_eval_runs_created_at", "eval_runs", ["created_at"])
    op.create_table(
        "turn_evidence",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.String(128),
            sa.ForeignKey("conversations.id"),
            nullable=False,
        ),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("retrieved_chunks", sa.JSON()),
        sa.Column("intent", sa.String(32)),
        sa.Column("assistant_message_id", sa.Integer()),
        sa.Column(
            "created_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.current_timestamp(),
        ),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_index(
        "ix_turn_evidence_conversation_id", "turn_evidence", ["conversation_id"]
    )
    op.create_index(
        "ix_turn_evidence_assistant_message_id",
        "turn_evidence",
        ["assistant_message_id"],
    )
    # 历史迁移测试允许跳过第四至六章；保留这种已存在的兼容入口。
    if not sa.inspect(bind).has_table("low_confidence_questions"):
        op.create_table(
            "low_confidence_questions",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("question", sa.Text(), nullable=False),
            sa.Column(
                "conversation_id",
                sa.String(128),
                sa.ForeignKey("conversations.id"),
                nullable=False,
            ),
            sa.Column("entry_point", sa.String(64), nullable=False),
            sa.Column("reason", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index(
            "ix_low_confidence_questions_conversation_id",
            "low_confidence_questions",
            ["conversation_id"],
        )
    with op.batch_alter_table("low_confidence_questions") as batch:
        batch.add_column(sa.Column("retrieved_chunks", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("matched_review_id", big_id(), nullable=True))
        batch.add_column(sa.Column("turn_id", sa.String(64), nullable=True))
        batch.create_index(
            "ix_low_confidence_questions_matched_review_id", ["matched_review_id"]
        )
        batch.create_foreign_key(
            "fk_lcq_review",
            "review_queue",
            ["matched_review_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.create_unique_constraint("uq_lcq_turn_entry", ["turn_id", "entry_point"])


def downgrade():
    with op.batch_alter_table("low_confidence_questions") as batch:
        batch.drop_constraint("uq_lcq_turn_entry", type_="unique")
        batch.drop_constraint("fk_lcq_review", type_="foreignkey")
        batch.drop_index("ix_low_confidence_questions_matched_review_id")
        for name in ("turn_id", "matched_review_id", "retrieved_chunks"):
            batch.drop_column(name)
    for name in ("turn_evidence", "eval_runs", "review_queue"):
        op.drop_table(name)
