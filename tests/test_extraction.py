from fastapi.testclient import TestClient
import pytest

from tests.fakes import FakeChatModel


def test_extract_returns_fixed_fields(make_app):
    model = FakeChatModel(
        structured_args={
            "order_id": "1001",
            "request_type": "换货",
            "expected_solution": "换大一码",
        }
    )
    app = make_app(model)
    with TestClient(app) as client:
        response = client.post(
            "/aftersales/extract",
            json={"text": "订单 1001 的卫衣小了，想换大一码"},
        )
    assert response.status_code == 200
    assert response.json() == {
        "order_id": "1001",
        "request_type": "换货",
        "expected_solution": "换大一码",
    }
    assert model.structured_method == "function_calling"


def test_extract_missing_information_is_null(make_app):
    model = FakeChatModel(
        structured_args={
            "order_id": None,
            "request_type": "咨询",
            "expected_solution": None,
        }
    )
    app = make_app(model)
    with TestClient(app) as client:
        response = client.post("/aftersales/extract", json={"text": "想问一下退货流程"})
    assert response.status_code == 200
    assert response.json()["order_id"] is None
    assert response.json()["expected_solution"] is None


def test_extract_invalid_enum_returns_502(make_app):
    model = FakeChatModel(
        structured_args={
            "order_id": None,
            "request_type": "不存在的类型",
            "expected_solution": None,
        }
    )
    app = make_app(model)
    with TestClient(app) as client:
        response = client.post("/aftersales/extract", json={"text": "随便说点什么"})
    assert response.status_code == 502
    assert "不符合约定格式" in response.json()["detail"]


def test_extract_upstream_failure_returns_502(make_app):
    app = make_app(FakeChatModel(fail=True))
    with TestClient(app) as client:
        response = client.post("/aftersales/extract", json={"text": "想退货"})
    assert response.status_code == 502
    assert "模型服务暂时不可用" in response.json()["detail"]


def test_extract_blank_text_returns_422(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.post("/aftersales/extract", json={"text": "  "})
    assert response.status_code == 422


@pytest.mark.parametrize("method", ["json_schema", "json_mode"])
def test_extract_uses_configured_structured_method(make_app, method):
    model = FakeChatModel(
        structured_args={
            "order_id": None,
            "request_type": "咨询",
            "expected_solution": None,
        }
    )
    app = make_app(model, structured_output_method=method)
    with TestClient(app) as client:
        response = client.post("/aftersales/extract", json={"text": "问问退货流程"})
    assert response.status_code == 200
    assert model.structured_method == method
