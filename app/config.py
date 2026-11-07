from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置。环境变量名与字段名大小写不敏感地对应。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    llm_base_url: str = Field(min_length=1)
    llm_api_key: SecretStr = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    llm_temperature: float = Field(default=0.3, ge=0, le=2)
    llm_reasoning_effort: Literal["none", "low", "medium", "high"] = "medium"
    intent_model: str = ""
    intent_backend: Literal["chat", "jev", "jev_scope"] = "chat"
    jev_api_key: SecretStr = SecretStr("")
    jev_base_url: str = "https://openrouter.ai/api"
    jev_model: str = "typesafe/jev-1.14"
    intent_small_model: str = ""
    intent_mode: Literal["accuracy"] = "accuracy"
    intent_conf_threshold: float = Field(default=0.8, ge=0, le=1)
    # 旧配置只保留读取能力；三层上下文预算不再使用该值。
    history_max_tokens: int = Field(default=2000, ge=0)
    model_context_window: int = Field(default=0, ge=0)
    context_budget_turns: int = Field(default=20, ge=1)
    max_user_input_tokens: int = Field(default=2000, ge=1)
    max_output_tokens: int = Field(default=10000, ge=1)
    system_prompt_tokens: int = Field(default=700, ge=1)
    evidence_tokens_per_chunk: int = Field(default=160, ge=1)
    rerank_top_k: int = Field(default=10, ge=1, le=50)
    layer1_ratio: float = Field(default=0.7, ge=0, le=1)
    layer2_reply_keep_chars: int = Field(default=60, ge=1)
    layer2_tool_keep_tokens: int = Field(default=200, ge=1)
    tool_result_max_tokens: int = Field(default=3000, ge=1)
    agent_step_ai_tokens: int = Field(default=500, ge=1)
    summary_inject_segments: int = Field(default=3, ge=1)
    summary_tokens_per_segment: int = Field(default=250, ge=1)
    budget_safety_margin: int = Field(default=1000, ge=0)
    zh_chars_per_token: float = Field(default=1.2, gt=0)
    context_window_max_tokens: int = Field(default=0, ge=0)
    summary_model: str = ""
    summary_base_url: str = ""
    summary_api_key: SecretStr = SecretStr("")
    database_url: str = Field(min_length=1)
    checkpoint_path: Path = Path("data/langgraph-checkpoints.sqlite")
    agent_max_steps: int = Field(
        default=6,
        ge=1,
        validation_alias=AliasChoices("MAX_AGENT_STEPS", "AGENT_MAX_STEPS"),
    )
    knowledge_dir: Path = Path("knowledge")
    rag_eval_dir: Path = Path("data/rag-eval")
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = ""
    flywheel_dir: Path = Path("data/ch09")
    # 默认值来自 ch09-linear-v2 权重的 pet300 校准；改权重后重跑校准再更新。
    evidence_confidence_threshold: float | None = Field(default=0.14005528638760248, ge=0, le=1)
    evidence_selfcheck: bool = True
    retrieved_snapshot_size: int = Field(default=3, ge=1, le=20)
    rag_eval_concurrency: int = Field(default=10, gt=0, le=32)
    embedding_api_key: SecretStr = Field(min_length=1)
    embedding_base_url: str = Field(
        default="https://api.siliconflow.cn/v1", min_length=1
    )
    embedding_model: str = Field(default="BAAI/bge-m3", min_length=1)
    embedding_text_format: Literal["standard", "python-original"] = "standard"
    milvus_uri: str = Field(default="http://127.0.0.1:19530", min_length=1)
    milvus_collection: str = Field(default="knowledge_hybrid_v1", min_length=1)
    retrieval_top_k: int = Field(default=10, gt=0, le=20)
    retrieval_min_score: float = Field(default=0.55, ge=-1, le=1)
    retrieval_strategy: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_min_score: float = Field(default=0.05, ge=0, le=1)
    retrieval_timeout_seconds: float = Field(default=60, gt=0)
    coreference_timeout_seconds: float = Field(default=5, gt=0)
    # 意图分类每阶段的等待上限；超时落到“其他”固定话术，高峰期上游变慢时可调大。
    intent_timeout_seconds: float = Field(default=5, gt=0)
    mining_batch_size: int = Field(default=20, gt=0)
    dedupe_threshold: float = Field(default=0.92, ge=-1, le=1)
    tool_timeout_seconds: float = Field(default=5.0, gt=0)
    mcp_tool_timeout_seconds: float = Field(default=10.0, gt=0)
    mcp_logistics_url: str = "http://127.0.0.1:8101/mcp"
    mcp_aftersales_url: str = "http://127.0.0.1:8102/mcp"
    demo_ticket_delay_seconds: float = Field(default=0, ge=0)
    tool_max_retries: int = Field(default=2, ge=0, le=5)
    structured_output_method: Literal[
        "function_calling", "json_schema", "json_mode"
    ] = "function_calling"
    shop_name: str = "电商智能客服系统"

    @model_validator(mode="after")
    def validate_jev_settings(self):
        """默认分类不要求 Jev 配置；启用后只校验本地值，不请求服务。"""
        if self.intent_backend in {"jev", "jev_scope"}:
            from urllib.parse import urlsplit

            if not self.jev_api_key.get_secret_value().strip():
                raise ValueError("启用 Jev 时必须填写 JEV_API_KEY")
            base_url = self.jev_base_url.strip()
            try:
                address = urlsplit(base_url)
                address.port
            except ValueError:
                raise ValueError("JEV_BASE_URL 必须是有效的 HTTP(S) 地址") from None
            if (address.scheme not in {"http", "https"} or not address.hostname
                    or address.username or address.password or address.query or address.fragment
                    or any(char.isspace() for char in base_url)):
                raise ValueError("JEV_BASE_URL 必须是无凭证、查询参数和片段的 HTTP(S) 地址")
            self.jev_base_url = base_url
            if not self.jev_model.strip():
                raise ValueError("启用 Jev 时 JEV_MODEL 不能为空")
        return self

    @field_validator("evidence_confidence_threshold", mode="before")
    @classmethod
    def empty_confidence_threshold(cls, value):
        return None if value == "" else value

    @field_validator("llm_api_key", "embedding_api_key")
    @classmethod
    def api_key_must_not_be_blank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("API Key 不能为空")
        return value

    @property
    def api_key(self) -> str:
        return self.llm_api_key.get_secret_value()

    @property
    def max_agent_steps(self) -> int:
        """预算公式与既有调用共用同一个最大步数。"""

        return self.agent_max_steps

    @property
    def summary_key(self) -> str:
        """摘要密钥未填写时逐项复用聊天模型配置。"""

        return self.summary_api_key.get_secret_value() or self.api_key

    @property
    def embedding_key(self) -> str:
        return self.embedding_api_key.get_secret_value()


def load_settings(env_file: str | None = ".env") -> Settings:
    """读取配置；缺少必填项时给出可以直接照做的错误信息。"""

    try:
        return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]
    except ValidationError as exc:
        # 模型级校验没有字段位置；只展示自定义说明，避免输出整份配置。
        root_errors = [item["msg"] for item in exc.errors() if not item["loc"]]
        if root_errors:
            raise RuntimeError("；".join(root_errors)) from None
        key_fields = {"llm_api_key", "embedding_api_key"}
        invalid = [
            str(item["loc"][0]).upper()
            for item in exc.errors()
            if item["type"] in {"missing", "string_too_short", "too_short"}
            or (
                item["type"] == "value_error"
                and str(item["loc"][0]) in key_fields
            )
        ]
        if invalid:
            raise RuntimeError(
                f"缺少必填配置或值为空：{', '.join(invalid)}。"
                "请复制 .env.example 为 .env 并填写。"
            ) from None
        raise


class DatabaseSettings(BaseSettings):
    """只读取数据库地址，供 Alembic 等不加载模型配置的入口使用。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str = Field(min_length=1)


def load_database_url(env_file: str | None = ".env") -> str:
    try:
        return DatabaseSettings(_env_file=env_file).database_url  # pyright: ignore[reportCallIssue]
    except ValidationError:
        raise RuntimeError(
            "缺少必填配置或值为空：DATABASE_URL。"
            "请复制 .env.example 为 .env 并填写。"
        ) from None
