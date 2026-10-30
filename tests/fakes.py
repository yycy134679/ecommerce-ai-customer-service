from __future__ import annotations

import json
import math
import zlib
import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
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
    structured_queue: list[Any] = Field(default_factory=list)
    coreference_queue: list[Any] = Field(default_factory=list)
    refund_review_queue: list[Any] = Field(default_factory=list)
    refund_review_seen: list[list[BaseMessage]] = Field(default_factory=list)
    expansion_queue: list[Any] = Field(default_factory=list)
    structured_usage: dict[str, Any] | None = None
    coreference_usage: dict[str, Any] | None = None
    expansion_usage: dict[str, Any] | None = None
    structured_method: str | None = None
    structured_calls: int = 0
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    structured_seen: list[list[BaseMessage]] = Field(default_factory=list)
    bind_calls: list[dict[str, Any]] = Field(default_factory=list)
    delay: float = 0.0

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
        turn = self.turns.pop(0) if self.turns else {"text": ""}
        if turn.get("fail"):
            raise RuntimeError("fake upstream failure")
        calls = [
            {
                "name": call["name"],
                "args": call.get("args", {}),
                "id": call.get("id", f"call_{index}"),
                "type": "tool_call",
            }
            for index, call in enumerate(turn.get("tool_calls", []))
        ]
        message_fields: dict[str, Any] = {
            "content": turn.get("text", ""),
            "tool_calls": calls,
        }
        usage = turn.get("usage_metadata")
        if usage is not None:
            message_fields["usage_metadata"] = usage
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(**message_fields)
                )
            ]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        turn = self.turns.pop(0) if self.turns else {"text": ""}
        delay = float(turn.get("delay", self.delay) or 0)
        if delay:
            await asyncio.sleep(delay)
        self.seen.append(list(messages))
        if self.fail:
            raise RuntimeError("fake upstream failure")
        if turn.get("fail"):
            raise RuntimeError("fake upstream failure")
        chunks: list[ChatGenerationChunk] = []
        for character in turn.get("text", ""):
            chunks.append(
                ChatGenerationChunk(message=AIMessageChunk(content=character))
            )
        for index, call in enumerate(turn.get("tool_calls", [])):
            chunks.append(
                ChatGenerationChunk(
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
            )
        usage = turn.get("usage_metadata")
        if usage is not None:
            if chunks:
                chunks[-1] = chunks[-1].model_copy(
                    update={
                        "message": chunks[-1].message.model_copy(
                            update={"usage_metadata": usage}
                        )
                    }
                )
            else:
                chunks.append(
                    ChatGenerationChunk(
                        message=AIMessageChunk(content="", usage_metadata=usage)
                    )
                )
        for chunk in chunks:
            yield chunk

    def with_structured_output(
        self,
        schema: type,
        *,
        method: str = "json_schema",
        include_raw: bool = False,
        **kwargs: Any,
    ) -> RunnableLambda:
        self.structured_method = method

        async def run(messages: Any) -> Any:
            if self.fail:
                raise RuntimeError("fake upstream failure")
            if schema.__name__ == "RefundClaimReview":
                self.refund_review_seen.append(list(messages))
            else:
                self.structured_seen.append(list(messages))
            self.structured_calls += 1
            if schema.__name__ == "RefundClaimReview":
                item = self.refund_review_queue.pop(0) if self.refund_review_queue else {"unsupported": []}
            elif schema.__name__ == "CoreferenceDecision":
                original = json.loads(messages[-1].content)["当前原话"]
                item = self.coreference_queue.pop(0) if self.coreference_queue else {
                    "resolved_query": original, "order_id": None, "about_specific_order": False,
                }
            elif schema.__name__ == "QueryExpansion":
                item = self.expansion_queue.pop(0) if self.expansion_queue else {
                    "queries": ["退款办理条件", "退货退款流程", "售后申请政策"],
                }
            else:
                item = self.structured_queue.pop(0) if self.structured_queue else (self.structured_args or {})
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, schema):
                parsed = item
            else:
                if hasattr(item, "model_dump"):
                    item = item.model_dump()
                parsed = schema.model_validate(item)
            if not include_raw:
                return parsed
            raw_fields: dict[str, Any] = {"content": ""}
            usage = (self.coreference_usage if schema.__name__ == "CoreferenceDecision" else
                     self.expansion_usage if schema.__name__ == "QueryExpansion" else self.structured_usage)
            if usage is not None:
                raw_fields["usage_metadata"] = usage
            return {
                "raw": AIMessage(**raw_fields),
                "parsed": parsed,
                "parsing_error": None,
            }

        return RunnableLambda(run)


class FakeEmbeddings(Embeddings):
    """按字符二元组散列出的确定性假向量，不访问网络。"""

    def __init__(
        self,
        dimension: int = 4096,
        fail_on_document_call: int | None = None,
    ) -> None:
        self.dimension = dimension
        self.document_calls = 0
        self.query_calls = 0
        self.fail_on_document_call = fail_on_document_call
        self.embedded_texts: list[str] = []

    def _embed(self, text: str) -> list[float]:
        cleaned = "".join(text.split())
        vector = [0.0] * self.dimension
        if not cleaned:
            return vector
        if len(cleaned) == 1:
            grams = [cleaned]
        else:
            grams = [cleaned[index : index + 2] for index in range(len(cleaned) - 1)]
        for gram in grams:
            seed = zlib.crc32(gram.encode("utf-8"))
            vector[seed % self.dimension] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        if self.fail_on_document_call == self.document_calls:
            raise RuntimeError("fake embedding failure")
        self.embedded_texts.extend(texts)
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)
