from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

from tests.fakes import FakeChatModel
from tests.helpers import chat


def test_history_is_trimmed_to_budget_and_keeps_newest(make_app):
    model = FakeChatModel(replies=["最新回答"])
    app = make_app(model, history_max_tokens=120)
    session_id = "long-session"
    history = []
    for index in range(12):
        history.append(HumanMessage(content=f"旧问题{index}" + "详细描述" * 30))
        history.append(AIMessage(content=f"旧回答{index}" + "补充说明" * 30))
    app.state.sessions._histories[session_id] = history

    chat(app, "最新问题", session_id=session_id)

    messages = model.seen[-1]
    assert messages[0].type == "system"
    sent_history = messages[1:-1]
    assert sent_history[0].type == "human"
    assert count_tokens_approximately(sent_history) <= 120
    joined = "".join(message.content for message in sent_history)
    assert "旧问题11" in joined
    assert "旧问题0" not in joined
    assert messages[-1].content == "最新问题"


def test_full_history_is_not_lost(make_app):
    model = FakeChatModel(replies=["回答"])
    app = make_app(model, history_max_tokens=120)
    session_id = "keep-all"
    history = [
        HumanMessage(content="旧问题" + "很多字" * 80),
        AIMessage(content="旧回答" + "很多字" * 80),
    ]
    app.state.sessions._histories[session_id] = history
    chat(app, "新问题", session_id=session_id)
    stored = app.state.sessions.history(session_id)
    assert len(stored) == 4
    assert stored[0].content.startswith("旧问题")
