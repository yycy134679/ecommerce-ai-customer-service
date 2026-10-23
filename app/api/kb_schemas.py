from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# 先挡住异常大的请求；真正的 1 MiB 限制在材料存储层按 UTF-8 字节执行。
MAX_MATERIAL_CHARS = 4 * 1024 * 1024


class ManualMaterialRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    content_type: Literal["faq", "policy", "manual"] = "manual"
    content: str = Field(min_length=1, max_length=MAX_MATERIAL_CHARS)

    @field_validator("title", "content")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("不能为空")
        return value


class KnowledgeSearchRequest(BaseModel):
    category: str | None = Field(default=None, max_length=255)
    query: str = Field(min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("检索问题不能为空")
        return value
