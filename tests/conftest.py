from __future__ import annotations

from typing import Any

import pytest

from app.config import Settings
from app.db import models  # noqa: F401  注册所有表
from app.db.base import Base
from app.factory import create_app
from app.routes import get_model_dep
from tests.fakes import FakeChatModel


@pytest.fixture
def make_app(tmp_path):
    counter = {"value": 0}

    def build(model: FakeChatModel, **overrides: Any):
        counter["value"] += 1
        values = {
            "llm_base_url": "http://upstream.test/v1",
            "llm_api_key": "test-key",
            "llm_model": "test-model",
            "history_max_tokens": 120,
            "shop_name": "测试店铺",
            "database_url": (
                f"sqlite+pysqlite:///{tmp_path}/test-{counter['value']}.sqlite"
            ),
        }
        values.update(overrides)
        app = create_app(Settings(**values))
        Base.metadata.create_all(app.state.database.engine)
        app.dependency_overrides[get_model_dep] = lambda: model
        return app

    return build
