from __future__ import annotations

from typing import Any

import pytest

from app.config import Settings
from app.factory import create_app
from app.routes import get_model_dep
from tests.fakes import FakeChatModel


@pytest.fixture
def make_app():
    def build(model: FakeChatModel, **overrides: Any):
        values = {
            "llm_base_url": "http://upstream.test/v1",
            "llm_api_key": "test-key",
            "llm_model": "test-model",
            "history_max_tokens": 120,
            "shop_name": "测试店铺",
        }
        values.update(overrides)
        app = create_app(Settings(**values))
        app.dependency_overrides[get_model_dep] = lambda: model
        return app

    return build
