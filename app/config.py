from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置。环境变量名与字段名大小写不敏感地对应。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_base_url: str = Field(min_length=1)
    llm_api_key: SecretStr = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    llm_temperature: float = Field(default=0.3, ge=0, le=2)
    llm_reasoning_effort: Literal["low", "medium", "high"] = "medium"
    intent_model: str = ""
    intent_small_model: str = ""
    intent_mode: Literal["accuracy"] = "accuracy"
    intent_conf_threshold: float = Field(default=0.8, ge=0, le=1)
    history_max_tokens: int = Field(default=2000, gt=0)
    database_url: str = Field(min_length=1)
    checkpoint_path: Path = Path("data/langgraph-checkpoints.sqlite")
    agent_max_steps: int = Field(default=6, ge=1)
    knowledge_dir: Path = Path("knowledge")
    rag_eval_dir: Path = Path("data/rag-eval")
    rag_eval_concurrency: int = Field(default=10, gt=0, le=32)
    embedding_api_key: SecretStr = Field(min_length=1)
    embedding_base_url: str = Field(
        default="https://api.siliconflow.cn/v1", min_length=1
    )
    embedding_model: str = Field(default="BAAI/bge-m3", min_length=1)
    milvus_uri: str = Field(default="http://127.0.0.1:19530", min_length=1)
    milvus_collection: str = Field(default="knowledge_hybrid_v1", min_length=1)
    retrieval_top_k: int = Field(default=10, gt=0, le=20)
    retrieval_min_score: float = Field(default=0.55, ge=-1, le=1)
    retrieval_strategy: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_min_score: float = Field(default=0.05, ge=0, le=1)
    retrieval_timeout_seconds: float = Field(default=60, gt=0)
    mining_batch_size: int = Field(default=20, gt=0)
    dedupe_threshold: float = Field(default=0.92, ge=-1, le=1)
    tool_timeout_seconds: float = Field(default=3.0, gt=0)
    tool_max_retries: int = Field(default=2, ge=0, le=5)
    structured_output_method: Literal[
        "function_calling", "json_schema", "json_mode"
    ] = "function_calling"
    shop_name: str = "MewHelp"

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
    def embedding_key(self) -> str:
        return self.embedding_api_key.get_secret_value()


def load_settings(env_file: str | None = ".env") -> Settings:
    """读取配置；缺少必填项时给出可以直接照做的错误信息。"""

    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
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
        return DatabaseSettings(_env_file=env_file).database_url
    except ValidationError:
        raise RuntimeError(
            "缺少必填配置或值为空：DATABASE_URL。"
            "请复制 .env.example 为 .env 并填写。"
        ) from None
