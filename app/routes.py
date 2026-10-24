"""兼容入口：保留第一章测试与外部调用使用的依赖函数和路由。"""

from .api.deps import (
    get_agent_runtime_dep,
    get_database_dep,
    get_knowledge_dep,
    get_material_store_dep,
    get_model_dep,
    get_settings_dep,
    get_tool_registry_dep,
    get_vector_tasks_dep,
)
from .api.routes import router, sse

__all__ = [
    "router",
    "sse",
    "get_settings_dep",
    "get_agent_runtime_dep",
    "get_model_dep",
    "get_database_dep",
    "get_tool_registry_dep",
    "get_knowledge_dep",
    "get_material_store_dep",
    "get_vector_tasks_dep",
]
