from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field


class FakeChatModel(BaseChatModel):
    """记录收到的消息，并按脚本返回流式文本或结构化数据。"""

    replies: list[str] = Field(default_factory=list)
    fail: bool = False
    structured_args: dict[str, Any] | None = None
    structured_method: str | None = None
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        if self.fail:
            raise RuntimeError("fake upstream failure")
        text = self.replies.pop(0) if self.replies else ""
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.seen.append(list(messages))
        if self.fail:
            raise RuntimeError("fake upstream failure")
        text = self.replies.pop(0) if self.replies else ""
        for character in text:
            yield ChatGenerationChunk(message=AIMessageChunk(content=character))

    def with_structured_output(
        self,
        schema: type,
        *,
        method: str = "json_schema",
        **kwargs: Any,
    ) -> RunnableLambda:
        self.structured_method = method

        async def run(_: Any) -> Any:
            if self.fail:
                raise RuntimeError("fake upstream failure")
            return schema.model_validate(self.structured_args or {})

        return RunnableLambda(run)
