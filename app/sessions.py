from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class SessionStore:
    """进程内会话历史。服务重启后清空，持久化留到后续章节。"""

    def __init__(self) -> None:
        self._histories: dict[str, list[BaseMessage]] = {}

    def history(self, session_id: str) -> list[BaseMessage]:
        return list(self._histories.get(session_id, []))

    def append_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        history = self._histories.setdefault(session_id, [])
        history.append(HumanMessage(content=user_text))
        history.append(AIMessage(content=assistant_text))
