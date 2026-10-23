"""记录证据不足的问题。"""
from alembic import op
import sqlalchemy as sa

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("low_confidence_questions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("conversation_id", sa.String(128), sa.ForeignKey("conversations.id"), nullable=False),
        sa.Column("entry_point", sa.String(64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False))
    op.create_index("ix_low_confidence_questions_conversation_id", "low_confidence_questions", ["conversation_id"])


def downgrade():
    op.drop_table("low_confidence_questions")
