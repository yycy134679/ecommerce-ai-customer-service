"""建立知识块与问答暂存表，退役 faq 表

Revision ID: 0004
Revises: 0003
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql


revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "knowledge_chunks",
        sa.Column(
            "id",
            mysql.BIGINT(unsigned=True),
            autoincrement=True,
            nullable=False,
            comment="chunk 主键,与 Milvus 集合主键对齐",
        ),
        sa.Column(
            "category",
            sa.String(length=255),
            nullable=False,
            comment="分类 / 上级标题路径,进向量化文本",
        ),
        sa.Column(
            "questions",
            sa.Text(),
            nullable=False,
            comment="问法或本节标题,多个问法换行分隔,进向量化文本",
        ),
        sa.Column(
            "answer",
            sa.Text(),
            nullable=False,
            comment="正文答案,进向量化文本",
        ),
        sa.Column(
            "content_hash",
            sa.CHAR(length=64),
            nullable=False,
            comment="category+questions+answer 的 SHA-256,重跑建库识别同一块",
        ),
        sa.Column(
            "section_path",
            sa.String(length=512),
            nullable=True,
            comment="章节路径,元数据,溯源用,不进向量",
        ),
        sa.Column(
            "content_type",
            sa.String(length=32),
            nullable=True,
            comment="内容类型:faq / policy / manual / qa_mined,元数据",
        ),
        sa.Column(
            "is_key_clause",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
            comment="是否关键条款,0 否 1 是,元数据",
        ),
        sa.Column(
            "prev_chunk_id",
            mysql.BIGINT(unsigned=True),
            nullable=True,
            comment="前一块指针,元数据",
        ),
        sa.Column(
            "next_chunk_id",
            mysql.BIGINT(unsigned=True),
            nullable=True,
            comment="后一块指针,元数据",
        ),
        sa.Column(
            "vector_id",
            sa.String(length=64),
            nullable=True,
            comment="Milvus 集合 knowledge 里的主键,写入后回填",
        ),
        sa.Column(
            "vectorize_status",
            sa.Enum(
                "pending",
                "done",
                name="knowledge_vectorize_status",
                create_constraint=True,
            ),
            nullable=False,
            server_default=sa.text("'pending'"),
            comment="待向量化 / 已向量化,双写幂等靠它",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
            comment="创建时间",
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.text(
                "CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"
            ),
            comment="更新时间",
        ),
        sa.ForeignKeyConstraint(
            ["prev_chunk_id"],
            ["knowledge_chunks.id"],
            name="fk_chunks_prev",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["next_chunk_id"],
            ["knowledge_chunks.id"],
            name="fk_chunks_next",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
        mysql_comment="知识库 chunk 原文权威源",
    )
    op.create_index(
        "uk_content_hash", "knowledge_chunks", ["content_hash"], unique=True
    )
    op.create_index("idx_category", "knowledge_chunks", ["category"])
    op.create_index(
        "idx_vectorize_status", "knowledge_chunks", ["vectorize_status"]
    )

    op.create_table(
        "qa_extraction_staging",
        sa.Column(
            "id",
            mysql.BIGINT(unsigned=True),
            autoincrement=True,
            nullable=False,
            comment="暂存行主键",
        ),
        sa.Column(
            "batch_no",
            sa.String(length=64),
            nullable=False,
            comment="抽取批次号,一批几十个会话跑一次,分批防串味、按批追溯",
        ),
        sa.Column(
            "source_ref",
            sa.String(length=255),
            nullable=True,
            comment="来源会话 / 导出文件标识,溯源用,不入最终知识库",
        ),
        sa.Column(
            "question",
            sa.Text(),
            nullable=False,
            comment="LLM 从会话抽出的用户问法",
        ),
        sa.Column(
            "answer",
            sa.Text(),
            nullable=False,
            comment="LLM 从会话抽出的客服答案",
        ),
        sa.Column(
            "category",
            sa.String(length=64),
            nullable=False,
            comment="LLM 从固定分类中选定,入库时作为知识块分类",
        ),
        sa.Column(
            "status",
            sa.Enum(
                "extracted",
                "kept",
                "discarded",
                name="qa_staging_status",
                create_constraint=True,
            ),
            nullable=False,
            server_default=sa.text("'extracted'"),
            comment="已抽出待去重 / 去重保留 / 去重丢弃",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
            comment="抽取写入时间",
        ),
        sa.PrimaryKeyConstraint("id"),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
        mysql_comment=(
            "历史对话抽 QA 的离线中转暂存表:分批抽取、整体去重,"
            "保留项入 knowledge_chunks,建库完成可清空"
        ),
    )
    op.create_index("idx_batch_no", "qa_extraction_staging", ["batch_no"])
    op.create_index("idx_status", "qa_extraction_staging", ["status"])

    op.drop_table("faq")


def downgrade() -> None:
    op.create_table(
        "faq",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("question", sa.String(length=255), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.drop_index("idx_status", table_name="qa_extraction_staging")
    op.drop_index("idx_batch_no", table_name="qa_extraction_staging")
    op.drop_table("qa_extraction_staging")
    op.drop_index("idx_vectorize_status", table_name="knowledge_chunks")
    op.drop_index("idx_category", table_name="knowledge_chunks")
    op.drop_index("uk_content_hash", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
