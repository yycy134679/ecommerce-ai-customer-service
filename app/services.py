from __future__ import annotations

from collections.abc import AsyncIterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from .config import Settings
from .prompts import chat_prompt


def trimmed_history(settings: Settings, history: list[BaseMessage]) -> list[BaseMessage]:
    """保留预算内最近的历史，并确保裁剪后从用户消息开始。"""

    return trim_messages(
        history,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=settings.history_max_tokens,
        start_on="human",
    )


async def stream_reply(
    model: BaseChatModel,
    settings: Settings,
    history: list[BaseMessage],
    message: str,
) -> AsyncIterator[str]:
    """逐块产出模型新增的文本，空块不产出。"""

    prompt_value = chat_prompt.invoke(
        {
            "shop_name": settings.shop_name,
            "history": trimmed_history(settings, history),
            "message": message,
        }
    )
    async for chunk in model.astream(prompt_value):
        text = chunk.text
        if text:
            yield text
