from __future__ import annotations

from typing import Any

import pytest

from app.config import Settings
from app.db import models  # noqa: F401  注册所有表
from app.db.base import Base
from app.factory import create_app
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.vector_store import InMemoryVectorStore
from app.routes import get_model_dep
from tests.fakes import FakeChatModel, FakeEmbeddings


@pytest.fixture
def make_app(tmp_path):
    counter = {"value": 0}

    def build(model: FakeChatModel, **overrides: Any):
        summary_model = overrides.pop("summary_model", None)
        if summary_model is None:
            summary_model = FakeChatModel(fail=True)
        counter["value"] += 1
        # 依赖导入可能把 .env 写进环境变量，测试显式使用默认值隔离本机配置。
        values = {name: field.default for name, field in Settings.model_fields.items()
                  if not field.is_required()}
        values.update({
            "llm_base_url": "http://upstream.test/v1",
            "llm_api_key": "test-key",
            "llm_model": "test-model",
            "embedding_api_key": "test-embedding-key",
            "model_context_window": 128000,
            "shop_name": "测试店铺",
            "knowledge_dir": str(tmp_path / "knowledge"),
            "database_url": (
                f"sqlite+pysqlite:///{tmp_path}/test-{counter['value']}.sqlite"
            ),
            "checkpoint_path": (
                f"{tmp_path}/checkpoints-{counter['value']}.sqlite"
            ),
        })
        values.update(overrides)
        app = create_app(
            Settings(_env_file=None, **values),
            chat_model=model,
            summary_model=summary_model,
        )
        Base.metadata.create_all(app.state.database.engine)
        store = InMemoryVectorStore()
        embeddings = FakeEmbeddings()
        app.state.vector_store = store
        app.state.embeddings = embeddings
        app.state.knowledge = KnowledgeBase(
            database=app.state.database,
            store=store,
            embeddings=embeddings,
            top_k=app.state.settings.retrieval_top_k,
            min_score=app.state.settings.retrieval_min_score,
        )
        app.dependency_overrides[get_model_dep] = lambda: model
        return app

    return build
