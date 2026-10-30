from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import AsyncExitStack, aclosing
from typing import Any, AsyncIterator, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from pydantic import ValidationError

from ..config import Settings
from ..db.database import Database
from ..knowledge.retrieval import KnowledgeBase
from ..repositories.conversations import (
    ensure_conversation, read_context, update_layer1_anchor, append_summary,
)
from ..repositories.messages import NewMessage, StoredMessage, append_messages, list_messages, list_dialogue_range
from ..services.events import ChatEvent
from ..services.context import (
    UserInputTooLong,
    budget_for,
    layer_tokens,
    log_budget,
    next_layer1_anchor,
    validate_user_input,
)
from ..services.summary import SummaryResult, summary_messages
from ..tools.registry import ToolRegistry
from .intent import IntentClassifier
from .graph import build_conversation_graph
from .react import ACTION_ORDER, ReActNodes
from .state import ConversationState
from .workflow import WorkflowNodes


logger = logging.getLogger(__name__)
STREAM_ERROR_MESSAGE = "模型服务暂时不可用，请稍后重试"


def _summary_failure_reason(exc: Exception) -> str:
    """只保留可诊断字段；不记录模型返回正文或请求信息。"""

    if isinstance(exc, ValidationError):
        details = []
        for error in exc.errors(include_input=False, include_url=False):
            location = ".".join(str(item) for item in error.get("loc", ()))
            message = str(error.get("msg") or "格式无效")
            details.append(f"{location}: {message}" if location else message)
        return f"ValidationError: {'; '.join(details)}"
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    suffix = f": HTTP {status}" if isinstance(status, int) else ""
    return f"{type(exc).__name__}{suffix}"


def _stored_tool_call_marker(call: dict[str, Any]) -> str:
    """把审计中的调用还原成文字，保留历史恢复需要的事实。"""

    name = str(call.get("name") or "工具")
    args = call.get("args")
    details: list[str] = []
    if name == "query_order" and isinstance(args, dict):
        order_id = args.get("order_id")
        if isinstance(order_id, (str, int)) and str(order_id).strip():
            details.append(f"订单号 {order_id}")
    if isinstance(args, dict) and args:
        rendered = json.dumps(
            args, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        details.append(f"参数 {rendered}")
    return f"{name}（{'；'.join(details)}）" if details else name


def _stored_messages_to_langchain(rows: list[StoredMessage]) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for row in rows:
        if row.role == "user":
            messages.append(HumanMessage(content=row.content, id=f"db-{row.id}",
                                         additional_kwargs={"db_id": row.id}))
        elif row.role == "assistant":
            calls = "、".join(_stored_tool_call_marker(call) for call in row.tool_calls)
            content = row.content + (f"（已调用 {calls}，结果从略）" if calls else "")
            if content:
                messages.append(AIMessage(content=content))
        # 工具结果只存在检查点；旧 tool 行不再恢复。
    return messages


class NoPendingOrderSelection(ValueError):
    """会话没有等待选单，接口应在发送响应头前返回 409。"""


def project_actions(items: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """只投影公开动作；退款动作必须携带已验证的订单号。"""
    found = {item.get("type"): item for item in (items or []) if isinstance(item, dict)}
    return [
        {"type": action, **({"order_id": found[action]["order_id"]} if action == "refund_form" else {})}
        for action in ACTION_ORDER
        if action in found and (action != "refund_form" or found[action].get("order_id"))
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
        self._summary_tasks: dict[str, asyncio.Task] = {}
        self._summary_model: BaseChatModel | None = None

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
        coreference_model: BaseChatModel | None = None,
        intent_model: BaseChatModel | IntentClassifier | None = None,
        summary_model: BaseChatModel | None = None,
        registry: ToolRegistry,
        knowledge: KnowledgeBase,
    ) -> None:
        if self._exit_stack is not None:
            return

        log_budget(self.settings)
        self._summary_model = summary_model or model
        self._registry = registry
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
                settings=self.settings,
                coreference_model=coreference_model,
                intent_model=intent_model,
                registry=registry,
                tool_timeout_seconds=self.settings.tool_timeout_seconds,
                tool_max_retries=self.settings.tool_max_retries,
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
        from ..flywheel.observability import instrument
        self._graph, self._langfuse = instrument(graph, self.settings)

    async def close(self) -> None:
        client = getattr(self, "_langfuse", None)
        if client is not None:
            try:
                await asyncio.to_thread(client.flush)
            except Exception:
                logger.warning("Langfuse 刷新失败")
        tasks = list(self._summary_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._summary_tasks.clear()
        self._summary_model = None
        stack, self._exit_stack = self._exit_stack, None
        self._checkpointer = None
        self._graph = None
        self._locks = {}
        if stack is not None:
            await stack.aclose()

    @staticmethod
    def _config(conversation_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": conversation_id}, "metadata": {"langfuse_session_id": conversation_id, "workload": "chat"}}

    async def _discard_thread(self, conversation_id: str) -> None:
        """幂等删除失败轮检查点；成功轮从不调用。"""

        checkpointer = self._checkpointer
        if checkpointer is None:
            return
        try:
            await checkpointer.adelete_thread(conversation_id)
        except Exception:
            logger.exception("清理会话检查点失败：%s", conversation_id)

    async def _discard_thread_despite_cancel(self, conversation_id: str) -> None:
        """连接取消时等清理完成再继续抛出取消，避免留下未完成检查点。"""

        task = asyncio.ensure_future(self._discard_thread(conversation_id))
        cancelled = False
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                cancelled = True
        task.result()
        if cancelled:
            raise asyncio.CancelledError()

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
            pending = self._pending_interrupt(snapshot)
            if pending and pending["kind"] == "confirm_ticket":
                from ..tools.executor import ToolContext, execute_tool
                preview = pending.get("preview") or {}
                args = {key: preview[key] for key in ("ticket_type", "description") if key in preview}
                await execute_tool(
                    self._registry,
                    {"id": pending["tool_call_id"], "name": "create_ticket", "args": args},
                    ToolContext(
                        self.database, conversation_id,
                        denied_calls={pending["tool_call_id"]: "顾客改发新消息，旧工单确认已失效"},
                        order_id=preview.get("order_id"),
                    ),
                    self.settings.tool_timeout_seconds, 0,
                )
                await asyncio.to_thread(append_messages, self.database, conversation_id,
                                        [NewMessage("user", snapshot.values["user_message"]),
                                         NewMessage("assistant", "原工单预览已取消")])
            if self._order_interrupt(snapshot) is not None:
                await asyncio.to_thread(
                    append_messages, self.database, conversation_id,
                    [NewMessage("user", snapshot.values["user_message"]),
                     NewMessage("assistant", "请选择要办理的订单")],
                )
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
            history = _stored_messages_to_langchain(rows)

        context = await asyncio.to_thread(read_context, self.database, conversation_id)
        turn_id = __import__("uuid").uuid4().hex
        state: dict[str, Any] = {
            **context,
            "messages": [*history, HumanMessage(content=message, id=f"turn-{turn_id}")],
            "conversation_id": conversation_id,
            "customer_id": customer_id,
            "user_message": message,
            "turn_id": turn_id,
        }
        if snapshot.metadata is None:
            state["refund_cases"] = {}
            state["active_refund_order_id"] = None
        return state, config

    @staticmethod
    def _order_interrupt(snapshot: StateSnapshot) -> dict[str, Any] | None:
        if snapshot.next != ("fetch_order",):
            return None
        for pending in snapshot.interrupts:
            payload = pending.value
            if isinstance(payload, dict) and payload.get("type") == "select_order":
                return {"kind": "select_order", "orders": payload["orders"]}
        return None

    @staticmethod
    def _pending_interrupt(snapshot: StateSnapshot) -> dict[str, Any] | None:
        for pending in snapshot.interrupts:
            payload = pending.value
            if isinstance(payload, dict) and payload.get("type") in {"select_order", "confirm_ticket"}:
                return {"kind": payload["type"], **{key: value for key, value in payload.items() if key != "type"}}
        return None

    async def _result_state(self, conversation_id: str) -> ConversationState:
        snapshot = await self.graph.aget_state(self._config(conversation_id))
        pending = self._pending_interrupt(snapshot)
        if pending is not None:
            return cast(ConversationState, {
                **snapshot.values, "interrupt": pending, "turn_status": "paused",
                "trace": {**snapshot.values.get("trace", {}), "order_fetch": "awaiting_selection"},
            })
        return await self._completed_state(conversation_id)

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

    async def wait_for_summaries(self) -> None:
        """测试可等所有已触发任务落库；聊天流不调用。"""
        while self._summary_tasks:
            pending = list(self._summary_tasks.items())
            await asyncio.gather(*(task for _, task in pending), return_exceptions=True)
            # 已完成任务的回调可能还在排队，不能依赖回调才能结束等待。
            for cid, task in pending:
                if task.done():
                    self._forget_summary(cid, task)

    def _forget_summary(self, cid: str, task: asyncio.Task) -> None:
        if self._summary_tasks.get(cid) is task:
            self._summary_tasks.pop(cid, None)

    async def _settle_context(self, state: ConversationState) -> None:
        """轮末已完成审计；结算失败只记日志，不撤回回复。"""
        cid = state["conversation_id"]
        try:
            latest = await asyncio.to_thread(read_context, self.database, cid)
            state = cast(ConversationState, {**state, **latest})
            anchor = next_layer1_anchor(self.settings, state)
            if anchor is not None and anchor > int(state.get("layer1_from_msg_id") or 0):
                await asyncio.to_thread(update_layer1_anchor, self.database, cid, anchor)
                logger.info("层1 降级 %s→%s conversation_id=%s",
                            state.get("layer1_from_msg_id") or 0, anchor, cid)
                state = cast(ConversationState, {**state, "layer1_from_msg_id": anchor})
            _, layer2 = layer_tokens(self.settings, state)
            budget = budget_for(self.settings)
            if layer2 <= budget.layer2:
                return
            if cid in self._summary_tasks:
                logger.info("summary skipped conversation_id=%s from_msg_id=%s upto_msg_id=%s 原因=已有任务",
                            cid, int(state.get("summary_upto_msg_id") or 0) + 1,
                            state.get("layer1_from_msg_id"))
                return
            upto = int(state.get("layer1_from_msg_id") or 0)
            previous = int(state.get("summary_upto_msg_id") or 0)
            if upto <= previous:
                return
            logger.info("summary trigger 层2 约 %s token > 预算 %s conversation_id=%s from_msg_id=%s upto_msg_id=%s",
                        layer2, budget.layer2, cid, previous + 1, upto)
            task = asyncio.create_task(self._summarize(cid, previous, upto, state.get("summary") or ""))
            self._summary_tasks[cid] = task
            task.add_done_callback(lambda completed: self._forget_summary(cid, completed))
        except Exception:
            logger.exception("层末结算失败 conversation_id=%s", cid)

    async def _summarize(self, cid: str, previous: int, upto: int, background: str) -> None:
        started = time.monotonic()
        logger.info("summary start conversation_id=%s from_msg_id=%s upto_msg_id=%s", cid, previous + 1, upto)
        try:
            rows = await asyncio.to_thread(list_dialogue_range, self.database, cid, previous, upto)
            if not rows:
                logger.info("summary skipped conversation_id=%s from_msg_id=%s upto_msg_id=%s 原因=无新增原文 elapsed_ms=%.1f",
                            cid, previous + 1, upto, (time.monotonic() - started) * 1000)
                return
            assert self._summary_model is not None
            summary_config = {}
            if getattr(self, "_langfuse", None) is not None:
                from langfuse.langchain import CallbackHandler
                summary_config = {"callbacks": [CallbackHandler(public_key=self.settings.langfuse_public_key)], "metadata": {"workload": "summary", "langfuse_session_id": cid}}
            response = await self._summary_model.ainvoke(summary_messages(background, rows), config=summary_config)
            parsed = SummaryResult.model_validate_json(response.content)
            # 锚点和投影的提交与下一轮入口互斥，模型请求不占会话锁。
            async with self.lock_for(cid):
                seq = await asyncio.to_thread(append_summary, self.database, cid,
                                               rows[0].id, upto, parsed.summary,
                                               self.settings.summary_inject_segments)
            logger.info("summary done 第%s段 conversation_id=%s from_msg_id=%s upto_msg_id=%s elapsed_ms=%.1f",
                        seq, cid, rows[0].id, upto, (time.monotonic() - started) * 1000)
        except asyncio.CancelledError:
            logger.info("summary skipped conversation_id=%s from_msg_id=%s upto_msg_id=%s 原因=应用关闭 elapsed_ms=%.1f",
                        cid, previous + 1, upto, (time.monotonic() - started) * 1000)
            raise
        except Exception as exc:
            # 不把 SDK 请求信息或模型原始输出写进错误日志。
            logger.warning("summary failed conversation_id=%s from_msg_id=%s upto_msg_id=%s reason=%s elapsed_ms=%.1f",
                           cid, previous + 1, upto, _summary_failure_reason(exc),
                           (time.monotonic() - started) * 1000)

    async def run_turn(
        self,
        conversation_id: str,
        message: str,
        *,
        customer_id: str = "guest",
    ) -> ConversationState:
        """非流式运行同一张图；失败时清理检查点后抛出。"""

        validate_user_input(self.settings, message)
        async with self.lock_for(conversation_id):
            try:
                state, config = await self._prepare_input(
                    conversation_id, message, customer_id
                )
                await self.graph.ainvoke(state, config)
                result = await self._result_state(conversation_id)
                if result.get("turn_status") == "succeeded":
                    await self._settle_context(result)
                return result
            except BaseException:
                await self._discard_thread(conversation_id)
                raise

    async def stream_turn(
        self, conversation_id: str, message: str, *, customer_id: str = "guest",
    ) -> AsyncIterator[ChatEvent]:
        """普通轮次与恢复轮次共用收流、完成判断和检查点清理。"""
        validate_user_input(self.settings, message)
        async with self.lock_for(conversation_id):
            try:
                state, config = await self._prepare_input(conversation_id, message, customer_id)
            except asyncio.CancelledError:
                await self._discard_thread_despite_cancel(conversation_id)
                raise
            except Exception:
                await self._discard_thread(conversation_id)
                logger.warning("准备会话失败：%s", conversation_id, exc_info=True)
                yield ChatEvent("error", {"message": STREAM_ERROR_MESSAGE})
                return
            async with aclosing(self._stream_graph(conversation_id, state, config)) as events:
                async for event in events:
                    yield event

    async def resume_turn(self, conversation_id: str, order_id: str | None = None, *,
                          confirmed: bool | None = None, confirmation_id: str | None = None) -> AsyncIterator[ChatEvent]:
        """会话锁内绑定当前暂停，校验类型后继续原轮次。"""
        async with self.lock_for(conversation_id):
            config = self._config(conversation_id)
            snapshot = await self.graph.aget_state(config)
            pending = self._pending_interrupt(snapshot)
            if pending is None:
                raise NoPendingOrderSelection("当前会话没有等待恢复的操作")
            if pending["kind"] == "confirm_ticket":
                if type(confirmed) is not bool or confirmation_id != pending["confirmation_id"] or order_id is not None:
                    raise NoPendingOrderSelection("工单确认已失效或与当前操作不匹配")
                value = {"confirmed": confirmed}
            else:
                if not order_id or confirmed is not None:
                    raise NoPendingOrderSelection("当前操作需要选择订单")
                value = order_id
            paused_sources = [
                dict(source)
                for source in snapshot.values.get("sources") or []
                if isinstance(source, dict)
            ]
            async with aclosing(
                self._stream_graph(
                    conversation_id,
                    Command(resume=value),
                    config,
                    initial_sources=paused_sources,
                )
            ) as events:
                async for event in events:
                    yield event

    async def _stream_graph(
        self,
        conversation_id: str,
        state,
        config,
        *,
        initial_sources: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        """普通轮与恢复轮共用的转发；恢复轮从暂停状态带入本轮来源。"""

        finished = False
        pending_sources: list[dict[str, Any]] = list(initial_sources or [])
        try:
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
                        # Agent 正文前公布最新完整来源；业务来源在工具前言之后出现同样允许。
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
                elif kind == "progress_start":
                    yield ChatEvent("progress_start", {"id": event.get("id"), "label": event.get("label")})
                elif kind == "progress_end":
                    yield ChatEvent("progress_end", {"id": event.get("id"), "ok": event.get("ok"), "result": event.get("result")})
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
                            "status": event.get("status"),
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

            final_state = await self._result_state(conversation_id)
            if final_state.get("interrupt") is not None:
                finished = True
                # 暂停是本次连接的终止事件：先公布已确定但尚未发送的来源。
                if pending_sources:
                    yield ChatEvent("sources", {"sources": pending_sources})
                yield ChatEvent("interrupt", final_state["interrupt"])
                return
            await self._settle_context(final_state)
            actions = project_actions(final_state.get("action_suggestions"))
            if actions:
                yield ChatEvent("actions", {"items": actions})
            finished = True
            yield ChatEvent("done", {"turn_id": final_state.get("turn_id")})
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("chat stream failed for %s", conversation_id, exc_info=True)
            await self._discard_thread(conversation_id)
            finished = True
            yield ChatEvent("error", {"message": STREAM_ERROR_MESSAGE})
        finally:
            if not finished:
                await self._discard_thread_despite_cancel(conversation_id)
