from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CHAR,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Index,
    func,
)
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


def utc_now() -> datetime:
    """数据库统一存 UTC 的朴素时间。"""

    return datetime.now(timezone.utc).replace(tzinfo=None)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False, default="guest")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="进行中")
    summary: Mapped[str | None] = mapped_column(Text, nullable=True, deferred=True)
    summary_upto_msg_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, deferred=True
    )
    layer1_from_msg_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, deferred=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tool_calls: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSON, nullable=True
    )
    tool_call_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )


class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uq_conversation_summaries_seq"),
        Index("ix_conversation_summaries_conversation_upto", "conversation_id", "upto_msg_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    from_msg_id: Mapped[int] = mapped_column(Integer, nullable=False)
    upto_msg_id: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )


def _bigint_id_type():
    """MySQL 使用无符号 BIGINT，SQLite 使用可自增的 INTEGER。"""

    return (
        BigInteger()
        .with_variant(mysql.BIGINT(unsigned=True), "mysql")
        .with_variant(Integer(), "sqlite")
    )


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(
        _bigint_id_type(), primary_key=True, autoincrement=True
    )
    category: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    questions: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(
        CHAR(64), nullable=False, unique=True
    )
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_key_clause: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prev_chunk_id: Mapped[int | None] = mapped_column(
        _bigint_id_type(),
        ForeignKey("knowledge_chunks.id", ondelete="SET NULL"),
        nullable=True,
    )
    next_chunk_id: Mapped[int | None] = mapped_column(
        _bigint_id_type(),
        ForeignKey("knowledge_chunks.id", ondelete="SET NULL"),
        nullable=True,
    )
    vector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vectorize_status: Mapped[str] = mapped_column(
        Enum(
            "pending",
            "done",
            name="knowledge_vectorize_status",
            create_constraint=True,
        ),
        nullable=False,
        default="pending",
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now, onupdate=utc_now
    )


class QaExtractionStaging(Base):
    __tablename__ = "qa_extraction_staging"

    id: Mapped[int] = mapped_column(
        _bigint_id_type(), primary_key=True, autoincrement=True
    )
    batch_no: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(
        Enum(
            "extracted",
            "kept",
            "discarded",
            name="qa_staging_status",
            create_constraint=True,
        ),
        nullable=False,
        default="extracted",
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )


class Ticket(Base):
    __tablename__ = "tickets"

    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    order_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id"), nullable=False
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)
    ticket_type: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="待处理")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now
    )


class LowConfidenceQuestion(Base):
    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id"), nullable=False, index=True)
    entry_point: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_chunks: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    matched_review_id: Mapped[int | None] = mapped_column(ForeignKey("review_queue.id", ondelete="SET NULL", name="fk_lcq_review"), nullable=True, index=True)
    turn_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    __table_args__ = (UniqueConstraint("turn_id", "entry_point", name="uq_lcq_turn_entry"),)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)


class ToolAuditLog(Base):
    """工具调用独立审计；无外键，允许记录已删除会话和无会话调用。"""

    __tablename__ = "tool_audit_logs"
    __table_args__ = (
        Index("idx_conversation_id", "conversation_id"),
        Index("idx_tool_name", "tool_name"),
        Index("idx_status", "status"),
        {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4", "comment": "工具调用审计留痕"},
    )
    id: Mapped[int] = mapped_column(_bigint_id_type(), primary_key=True, autoincrement=True, comment="审计主键")
    conversation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, comment="所属会话，无上下文为 NULL")
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True, comment="模型申请单 id")
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False, comment="工具名")
    tool_source: Mapped[str] = mapped_column(Enum("builtin", "mcp"), nullable=False, comment="工具来源")
    mcp_server: Mapped[str | None] = mapped_column(String(64), nullable=True, comment="来源 MCP Server 名")
    arguments: Mapped[Any | None] = mapped_column(JSON, nullable=True, comment="调用参数")
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True, comment="返回结果摘要")
    status: Mapped[str] = mapped_column(Enum("成功", "失败", "超时", "校验拦下", "权限拒绝"), nullable=False, comment="本次调用结局")
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True, comment="失败或拦截原因")
    retry_count: Mapped[int] = mapped_column(Integer().with_variant(mysql.TINYINT(unsigned=True), "mysql"), nullable=False, server_default="0", comment="实际重试次数")
    duration_ms: Mapped[int | None] = mapped_column(Integer().with_variant(mysql.INTEGER(unsigned=True), "mysql"), nullable=True, comment="耗时毫秒")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.current_timestamp(), comment="调用时间")


class ReviewQueue(Base):
    __tablename__ = "review_queue"
    id: Mapped[int] = mapped_column(_bigint_id_type(), primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512), nullable=False)
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text)
    occurrence_count: Mapped[int] = mapped_column(Integer().with_variant(mysql.INTEGER(unsigned=True), "mysql"), default=1, server_default="1")
    review_status: Mapped[str] = mapped_column(Enum("待审", "通过", "驳回"), default="待审", server_default="待审", index=True)
    approved_answer: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, onupdate=utc_now, server_default=func.current_timestamp())


class EvalRun(Base):
    __tablename__ = "eval_runs"
    id: Mapped[int] = mapped_column(_bigint_id_type(), primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(Enum("定时", "手动"), default="定时", server_default="定时")
    dataset_size: Mapped[int] = mapped_column(Integer().with_variant(mysql.INTEGER(unsigned=True), "mysql"))
    metrics: Mapped[Any] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, server_default=func.current_timestamp(), index=True)


class TurnEvidence(Base):
    """稳定轮次证据供事后反馈回捞，不依赖最新检查点。"""
    __tablename__ = "turn_evidence"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id"), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    retrieved_chunks: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    intent: Mapped[str | None] = mapped_column(String(32))
    assistant_message_id: Mapped[int | None] = mapped_column(Integer, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
