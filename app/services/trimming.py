from collections.abc import Iterable

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from ..config import Settings


TRUNCATED_TOOL_RESULT = "…（结果已截断）"


def count_tokens(settings: Settings, messages: Iterable[BaseMessage]) -> int:
    """全项目用同一个中文字符折算比例估算模型消息 token。"""

    return count_tokens_approximately(
        list(messages), chars_per_token=settings.zh_chars_per_token
    )


def truncate_tool_result(settings: Settings, message: ToolMessage) -> ToolMessage:
    """按单条工具结果预算截断正文，其余消息字段原样保留。"""

    content = message.content if isinstance(message.content, str) else str(message.content)
    if count_tokens(settings, [message]) <= settings.tool_result_max_tokens:
        return message

    limit = settings.tool_result_max_tokens

    def candidate(length: int) -> str:
        if length >= len(content):
            return content
        return content[:length] + TRUNCATED_TOOL_RESULT

    def fits(length: int) -> bool:
        return count_tokens(
            settings,
            [message.model_copy(update={"content": candidate(length)})],
        ) <= limit

    low, high = 0, len(content)
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    truncated = candidate(low) if fits(low) else ""
    return message.model_copy(update={"content": truncated})


def trimmed_history(
    settings: Settings,
    history: list[BaseMessage],
    *,
    max_tokens: int | None = None,
) -> list[BaseMessage]:
    """保留预算内最近的历史，并确保裁剪后从用户消息开始。"""

    if max_tokens is None:
        from .context import budget_for

        max_tokens = budget_for(settings).sliding
    if max_tokens <= 0:
        return []
    return trim_messages(
        history,
        strategy="last",
        token_counter=lambda messages: count_tokens(settings, messages),
        max_tokens=max_tokens,
        start_on="human",
    )
