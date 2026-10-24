from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Any, AsyncIterator, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from ..config import Settings
from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..repositories.conversations import ensure_conversation
from ..repositories.messages import StoredMessage, list_messages
from ..services.events import ChatEvent
from ..services.trimming import trimmed_history
from ..tools.registry import ToolRegistry
from .graph import build_conversation_graph
from .react import ACTION_ORDER, ReActNodes
from .state import ConversationState
from .workflow import WorkflowNodes


logger = logging.getLogger(__name__)
STREAM_ERROR_MESSAGE = "模型服务暂时不可用，请稍后重试"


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


def project_actions(items: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """只投影两个合法动作类型，去重并按固定顺序排列。"""

    found = {
        str(item.get("type") or "")
        for item in (items or [])
        if isinstance(item, dict)
    }
    return [
        {"type": action}
        for action in ACTION_ORDER
        if action in found
    ]


class AgentRuntime:
    """持有应用级图、检查点、会话锁和非流式/流式运行入口。"""

    def __init__(self, settings: Settings, database: Database) -> None:
        self.settings = settings
        self.database = database
        self._exit_stack: AsyncExitStack | None = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graph: CompiledStateGraph | None = None
        self._locks: dict[str, asyncio.Lock] = {}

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

    def lock_for(self, conversation_id: str) -> asyncio.Lock:
        """每个会话一把锁；不同会话不共享写路径。"""

        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    async def start(
        self,
        *,
        model: BaseChatModel,
        registry: ToolRegistry,
        knowledge: KnowledgeBase,
    ) -> None:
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
            workflow = WorkflowNodes(
                model=model,
                knowledge=knowledge,
                database=self.database,
                structured_output_method=self.settings.structured_output_method,
                retrieval_timeout_seconds=self.settings.retrieval_timeout_seconds,
            )
            react = ReActNodes(
                model=model,
                registry=registry,
                database=self.database,
                knowledge=knowledge,
                settings=self.settings,
            )
            graph = build_conversation_graph(
                checkpointer, workflow=workflow, react=react
            )
        except BaseException:
            await stack.aclose()
            raise

        self._locks = {}
        self._exit_stack = stack
        self._checkpointer = checkpointer
        self._graph = graph

    async def close(self) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._checkpointer = None
        self._graph = None
        self._locks = {}
        if stack is not None:
            await stack.aclose()

    @staticmethod
    def _config(conversation_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": conversation_id}}

    async def _discard_thread(self, conversation_id: str) -> None:
        """幂等删除失败轮检查点；成功轮从不调用。"""

        checkpointer = self._checkpointer
        if checkpointer is None:
            return
        try:
            await checkpointer.adelete_thread(conversation_id)
        except Exception:
            logger.exception("清理会话检查点失败：%s", conversation_id)

    async def _prepare_input(
        self,
        conversation_id: str,
        message: str,
        customer_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """锁内准备历史；无检查点时从 MySQL 兼容旧会话。"""

        await asyncio.to_thread(
            ensure_conversation, self.database, conversation_id
        )
        config = self._config(conversation_id)
        snapshot = await self.graph.aget_state(config)
        if snapshot.next:
            await self._discard_thread(conversation_id)
            snapshot = await self.graph.aget_state(config)
            if snapshot.next:
                raise RuntimeError("上一轮未完成，检查点清理失败")

        if snapshot.metadata is not None:
            history: list[BaseMessage] = []
        else:
            rows = await asyncio.to_thread(
                list_messages, self.database, conversation_id
            )
            history = trimmed_history(
                self.settings, _stored_messages_to_langchain(rows)
            )

        state: dict[str, Any] = {
            "messages": [*history, HumanMessage(content=message)],
            "conversation_id": conversation_id,
            "customer_id": customer_id,
            "user_message": message,
        }
        return state, config

    async def _completed_state(self, conversation_id: str) -> ConversationState:
        """读取最终 State，并验证图结束与审计成功。"""

        snapshot = await self.graph.aget_state(self._config(conversation_id))
        if snapshot.next:
            raise RuntimeError(f"图未完成，待执行节点：{snapshot.next!r}")
        state = cast(ConversationState, dict(snapshot.values))
        if state.get("turn_status") != "succeeded":
            raise RuntimeError(f"本轮未成功结束：{state.get('turn_status')}")
        if not str(state.get("final_answer") or "").strip():
            raise RuntimeError("本轮缺少最终回答")
        audit = dict((state.get("trace") or {}).get("audit") or {})
        if audit.get("written") is not True:
            raise RuntimeError("本轮消息审计没有成功写入")
        return state

    async def run_turn(
        self,
        conversation_id: str,
        message: str,
        *,
        customer_id: str = "guest",
    ) -> ConversationState:
        """非流式运行同一张图；失败时清理检查点后抛出。"""

        async with self.lock_for(conversation_id):
            try:
                state, config = await self._prepare_input(
                    conversation_id, message, customer_id
                )
                await self.graph.ainvoke(state, config)
                return await self._completed_state(conversation_id)
            except BaseException:
                await self._discard_thread(conversation_id)
                raise

    async def stream_turn(
        self,
        conversation_id: str,
        message: str,
        *,
        customer_id: str = "guest",
    ) -> AsyncIterator[ChatEvent]:
        """运行同一张图并映射为既有 SSE 事件。"""

        async with self.lock_for(conversation_id):
            completed = False
            pending_sources: list[dict[str, Any]] = []
            try:
                state, config = await self._prepare_input(
                    conversation_id, message, customer_id
                )
                yield ChatEvent("session", {"session_id": conversation_id})

                async for part in self.graph.astream(
                    state,
                    config,
                    stream_mode=["updates", "custom"],
                    version="v2",
                    durability="sync",
                ):
                    if not isinstance(part, dict) or part.get("type") != "custom":
                        continue
                    event = part.get("data")
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("kind")
                    if kind == "token":
                        origin = event.get("origin")
                        text = event.get("text")
                        if origin == "agent" and isinstance(text, str) and text:
                            if pending_sources:
                                yield ChatEvent(
                                    "sources", {"sources": pending_sources}
                                )
                                pending_sources = []
                            yield ChatEvent("token", {"content": text})
                        elif origin == "fixed" and isinstance(text, str) and text:
                            # 过闸后 Agent 失败时只显示固定兜底，不把强证据当成本轮引用。
                            pending_sources = []
                            yield ChatEvent("token", {"content": text})
                    elif kind == "tool_start":
                        yield ChatEvent(
                            "tool_start",
                            {
                                "id": event.get("id"),
                                "name": event.get("name"),
                                "label": event.get("label"),
                                "args": event.get("args") or {},
                            },
                        )
                    elif kind == "tool_end":
                        yield ChatEvent(
                            "tool_end",
                            {
                                "id": event.get("id"),
                                "name": event.get("name"),
                                "ok": event.get("ok"),
                                "attempts": event.get("attempts"),
                            },
                        )
                    elif kind == "sources":
                        sources = event.get("sources")
                        if isinstance(sources, list):
                            pending_sources = [
                                dict(source)
                                for source in sources
                                if isinstance(source, dict)
                            ]

                final_state = await self._completed_state(conversation_id)
                actions = project_actions(final_state.get("action_suggestions"))
                if actions:
                    yield ChatEvent("actions", {"items": actions})
                completed = True
                yield ChatEvent("done", {})
            except asyncio.CancelledError:
                await self._discard_thread(conversation_id)
                raise
            except Exception:
                await self._discard_thread(conversation_id)
                logger.warning(
                    "chat stream failed for %s", conversation_id, exc_info=True
                )
                yield ChatEvent("error", {"message": STREAM_ERROR_MESSAGE})
            finally:
                if not completed:
                    await self._discard_thread(conversation_id)
