from fastapi.testclient import TestClient

from tests.fakes import FakeChatModel


def test_chat_page_is_served_at_root(make_app):
    app = make_app(FakeChatModel())

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "MewHelp 售后对话" in response.text
    assert "把麻烦留在这里" in response.text
    assert "/app.js" in response.text
    assert "订单 1001 的物流到哪了" in response.text
    assert "可以查订单、物流和常见问题" in response.text


def test_chat_page_assets_are_served(make_app):
    app = make_app(FakeChatModel())

    with TestClient(app) as client:
        styles = client.get("/styles.css")
        script = client.get("/app.js")
        icon = client.get("/favicon.svg")

    assert styles.status_code == 200
    assert styles.headers["content-type"].startswith("text/css")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert "tool-badge" in script.text
    assert "tool-badge" in styles.text
    assert icon.status_code == 200
    assert icon.headers["content-type"].startswith("image/svg+xml")


def test_api_routes_take_priority_over_frontend(make_app):
    app = make_app(FakeChatModel())

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
