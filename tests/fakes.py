from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import Field


class FakeChatModel(BaseChatModel):
    """按剧本流式返回文字或工具调用，并记录每次调用收到的内容。"""

    turns: list[dict[str, Any]] = Field(default_factory=list)
    fail: bool = False
    structured_args: dict[str, Any] | None = None
    structured_method: str | None = None
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    bind_calls: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool],
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> "FakeChatModel":
        names = []
        for item in tools:
            if isinstance(item, BaseTool):
                names.append(item.name)
            elif isinstance(item, dict):
                names.append(str(item.get("name") or item.get("function", {}).get("name")))
            else:
                names.append(getattr(item, "__name__", str(item)))
        self.bind_calls.append({"names": names, "tool_choice": tool_choice})
        return self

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
        text = self.turns.pop(0).get("text", "") if self.turns else ""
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
        turn = self.turns.pop(0) if self.turns else {"text": ""}
        if turn.get("fail"):
            raise RuntimeError("fake upstream failure")
        for character in turn.get("text", ""):
            yield ChatGenerationChunk(message=AIMessageChunk(content=character))
        for index, call in enumerate(turn.get("tool_calls", [])):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(
                                call.get("args", {}), ensure_ascii=False
                            ),
                            "id": call.get("id", f"call_{index}"),
                            "index": index,
                        }
                    ],
                )
            )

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
