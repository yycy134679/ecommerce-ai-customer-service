import re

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


def test_knowledge_page_and_assets_are_served(make_app):
    app = make_app(FakeChatModel())

    with TestClient(app) as client:
        page = client.get("/kb")
        styles = client.get("/kb.css")
        script = client.get("/kb.js")
        api = client.get("/api/kb/materials")

    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "MewHelp 知识库" in page.text
    assert "材料清单" in page.text
    assert "检索自测" in page.text
    assert styles.status_code == 200
    assert styles.headers["content-type"].startswith("text/css")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert api.status_code == 200
    assert api.headers["content-type"].startswith("application/json")
    assert "materials" in api.json()


def test_chat_page_links_to_knowledge_page(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.get("/")
    assert 'href="/kb"' in response.text
    assert "打开知识库" in response.text


def test_chat_page_contains_empty_grouped_ticket_dialog(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        page = client.get("/")

    assert page.status_code == 200
    html = page.text
    assert 'id="ticket-dialog"' in html
    assert 'aria-labelledby="ticket-dialog-title"' in html
    assert 'id="ticket-form"' in html
    assert 'name="ticket_type"' in html
    assert 'name="description"' in html
    assert html.count("required") >= 2
    assert 'role="alert"' in html
    assert '<optgroup label="售后">' in html
    for category in ("退货退款", "仅退款", "换货", "补发", "维修", "其他"):
        assert f'value="{category}"' in html
    assert '<optgroup label="其他诉求">' in html
    assert 'value="投诉"' in html
    assert 'value="咨询"' in html
    assert "反馈类别" in html and "反馈描述" in html
    assert "不会自动转接人工客服" in html
    assert "不需要再次转人工" not in html


def test_chat_assets_wire_actions_to_ticket_endpoint(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        script = client.get("/app.js").text
        styles = client.get("/styles.css").text

    assert "/api/actions/create-ticket" in script
    assert "/api/actions/resume" in script
    assert "transfer_human" in script
    assert "create_ticket" in script
    assert "客服小猫" in script
    assert ".message-actions" in styles
    assert ".ticket-dialog" in styles
    assert "flex-wrap: wrap" in styles


def test_chat_script_batches_streaming_text_per_animation_frame(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        script = client.get("/app.js").text

    # 正文按动画帧合并追加：每帧只安排一次回调，冲刷时统一写入。
    assert re.search(r"requestAnimationFrame\s*\(", script)
    assert re.search(r"cancelAnimationFrame\s*\(", script)
