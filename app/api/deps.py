from __future__ import annotations

from fastapi import Request
from langchain_core.language_models import BaseChatModel

from ..config import Settings
from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..tools.registry import ToolRegistry


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_model_dep(request: Request) -> BaseChatModel:
    return request.app.state.chat_model


def get_database_dep(request: Request) -> Database:
    return request.app.state.database


def get_tool_registry_dep(request: Request) -> ToolRegistry:
    return request.app.state.tool_registry


def get_knowledge_dep(request: Request) -> KnowledgeBase:
    return request.app.state.knowledge
