from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from ..config import Settings
from ..db.database import Database
from ..repositories.conversations import ensure_conversation
from ..repositories.messages import StoredMessage, list_messages
from .graph import build_conversation_graph
from .state import ConversationState


def _stored_messages_to_langchain(rows: list[StoredMessage]) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for row in rows:
        if row.role == "user":
            messages.append(HumanMessage(content=row.content))
        elif row.role == "assistant":
            tool_calls = [
                {
                    "name": str(call.get("name") or ""),
                    "args": call.get("args") or {},
                    "id": str(call.get("id") or ""),
                    "type": "tool_call",
                }
                for call in row.tool_calls
                if call.get("name")
            ]
            messages.append(AIMessage(content=row.content, tool_calls=tool_calls))
        elif row.role == "tool" and row.tool_call_id:
            messages.append(
                ToolMessage(content=row.content, tool_call_id=row.tool_call_id)
            )
    return messages


class AgentRuntime:
    """持有应用级图、检查点和非流式运行入口。"""

    def __init__(self, settings: Settings, database: Database) -> None:
        self.settings = settings
        self.database = database
        self._exit_stack: AsyncExitStack | None = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graph: CompiledStateGraph | None = None

    @property
    def graph(self) -> CompiledStateGraph:
        if self._graph is None:
            raise RuntimeError("LangGraph 运行时尚未启动")
        return self._graph

    @property
    def checkpointer(self) -> AsyncSqliteSaver:
        if self._checkpointer is None:
            raise RuntimeError("LangGraph 运行时尚未启动")
        return self._checkpointer

    async def start(self) -> None:
        if self._exit_stack is not None:
            return

        checkpoint_path = self.settings.checkpoint_path
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        stack = AsyncExitStack()
        try:
            checkpointer = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(checkpoint_path))
            )
            await checkpointer.setup()
            graph = build_conversation_graph(checkpointer)
        except BaseException:
            await stack.aclose()
            raise

        self._exit_stack = stack
        self._checkpointer = checkpointer
        self._graph = graph

    async def close(self) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._checkpointer = None
        self._graph = None
        if stack is not None:
            await stack.aclose()

    async def run_turn(
        self,
        conversation_id: str,
        message: str,
        *,
        customer_id: str = "guest",
    ) -> ConversationState:
        """运行一轮图并返回最终状态，供测试、评估和后续入口共用。"""

        await asyncio.to_thread(
            ensure_conversation, self.database, conversation_id
        )
        config = {"configurable": {"thread_id": conversation_id}}
        snapshot = await self.graph.aget_state(config)
        if snapshot.metadata is not None:
            history: list[BaseMessage] = []
        else:
            rows = await asyncio.to_thread(
                list_messages, self.database, conversation_id
            )
            history = _stored_messages_to_langchain(rows)

        state: dict[str, Any] = {
            "messages": [*history, HumanMessage(content=message)],
            "conversation_id": conversation_id,
            "customer_id": customer_id,
            "user_message": message,
        }
        result = await self.graph.ainvoke(state, config)
        return result
