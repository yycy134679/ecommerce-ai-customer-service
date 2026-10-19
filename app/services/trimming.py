from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from ..config import Settings


def trimmed_history(settings: Settings, history: list[BaseMessage]) -> list[BaseMessage]:
    """保留预算内最近的历史，并确保裁剪后从用户消息开始。"""

    return trim_messages(
        history,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=settings.history_max_tokens,
        start_on="human",
    )
