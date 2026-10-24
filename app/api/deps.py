from __future__ import annotations

from fastapi import Request
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from ..config import Settings
from ..agent.runtime import AgentRuntime
from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..knowledge.materials import MaterialStore
from ..knowledge.vector_store import VectorStore
from ..knowledge.vectorization import VectorizationTasks
from ..tools.registry import ToolRegistry


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_agent_runtime_dep(request: Request) -> AgentRuntime:
    return request.app.state.agent_runtime


def get_model_dep(request: Request) -> BaseChatModel:
    return request.app.state.chat_model


def get_database_dep(request: Request) -> Database:
    return request.app.state.database


def get_tool_registry_dep(request: Request) -> ToolRegistry:
    return request.app.state.tool_registry


def get_knowledge_dep(request: Request) -> KnowledgeBase:
    return request.app.state.knowledge


def get_material_store_dep(request: Request) -> MaterialStore:
    return request.app.state.material_store


def get_vector_store_dep(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_embeddings_dep(request: Request) -> Embeddings:
    return request.app.state.embeddings


def get_vector_tasks_dep(request: Request) -> VectorizationTasks:
    return request.app.state.vector_tasks
