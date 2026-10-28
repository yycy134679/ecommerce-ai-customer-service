"""确定性 Workflow：查询理解、九类分流、退款售后、证据闸和审计。"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from ..config import Settings
from ..services.context import history_window, recent_dialogue
from ..db.database import Database
from ..knowledge.answering import citation_sources, record_low_confidence
from ..knowledge.retrieval import KnowledgeBase
from ..knowledge.understanding import QueryExpansion, QueryUnderstanding
from ..repositories.conversations import ensure_conversation
from ..repositories.messages import NewMessage, append_messages
from ..tools.business import list_customer_orders
from ..tools.executor import ToolContext, execute_tool
from ..tools.registry import ToolRegistry
from .intent import (
    ChatIntentClassifier, IntentClassifier, IntentClassificationError,
    IntentDecision, IntentLabel, INTENT_PROMPT,
)
from .query import COREFERENCE_PROMPT, CoreferenceDecision, mentioned_order_ids, recent_order_ids
from .state import ConversationState, TokenUsage
from .usage import accumulate_token_usage


class ExitRoute(str, Enum):
    """九类意图只能进入的五个固定出口。"""

    KNOWLEDGE = "知识类"
    BUSINESS_DATA = "业务数据类"
    COMPLAINT = "投诉"
    REFUND = "退款售后"
    SCRIPT_REPLY = "固定话术"


INTENT_TO_ROUTE: Mapping[IntentLabel, ExitRoute] = MappingProxyType(
    {
        IntentLabel.LOGISTICS: ExitRoute.BUSINESS_DATA,
        IntentLabel.HUMAN: ExitRoute.BUSINESS_DATA,
        IntentLabel.ORDER: ExitRoute.BUSINESS_DATA,
        IntentLabel.PRODUCT: ExitRoute.KNOWLEDGE,
        IntentLabel.REFUND: ExitRoute.REFUND,
        IntentLabel.AFTER_SALES: ExitRoute.REFUND,
        IntentLabel.COMPLAINT: ExitRoute.COMPLAINT,
        IntentLabel.SMALL_TALK: ExitRoute.SCRIPT_REPLY,
        IntentLabel.OTHER: ExitRoute.SCRIPT_REPLY,
    }
)


def route_for_intent(intent: str | IntentLabel) -> ExitRoute:
    """只接受九类白名单，出口由程序决定。"""

    label = intent if isinstance(intent, IntentLabel) else IntentLabel(intent)
    return INTENT_TO_ROUTE[label]


WORKFLOW_ENTRY = "workflow_forced_rag"

COMPLAINT_REPLY = (
    "很抱歉这次体验让你不满意。我可以帮你转人工，也可以帮你建一张工单，"
    "由人工客服继续跟进。你可以从下面两个操作中选择。"
)
COMPLAINT_ACTIONS = (
    {"type": "transfer_human", "label": "转人工"},
    {"type": "create_ticket", "label": "建工单"},
)
SMALL_TALK_REPLY = "你好，我是售后客服，可以帮你查询订单、物流和售后问题。"
OTHER_REPLY = "请说具体一些：你想查询订单、物流，还是办理退款或售后？"
EVIDENCE_FALLBACK = (
    "当前没有足够可靠的依据回答这个问题，我无法确认。"
    "你可以补充商品型号或具体情况，我会按补充信息继续查询。"
)
REFUND_EVIDENCE_FALLBACK = (
    "当前没有足够可靠的依据回答这个问题，我无法确认。"
    "你可以补充退款或售后的具体情况，我会继续帮你查询。"
)
SCOPE_FALLBACK = (
    "这个问题不在本店售后范围内，我无法回答。"
    "你可以问订单、物流、退款、发票或商品相关的问题。"
)
OUT_OF_SCOPE_CRITERION = "问题主体和场景属于本店电商售后范围"

GATE_CRITERIA = {
    "dense": "dense：至少一个候选的相似度达到下限",
    "hybrid_rerank": "hybrid_rerank：batch_eligible 为真且至少一个候选 eligible",
    "bm25": "bm25：有检索结果即可进入；BM25 分数只表示排名",
    "hybrid": "hybrid：有检索结果即可进入；RRF 分数只表示排名",
}


@dataclass(frozen=True)
class EvidenceGateDecision:
    """只根据各检索策略自己的分数口径决定证据是否够强。"""

    passed: bool
    reason: str
    stop_reason: str | None
    candidates: tuple[dict[str, Any], ...]
    criterion: str


@dataclass(frozen=True)
class AuditResult:
    written: bool
    message_count: int
    reason: str | None = None
    user_db_id: int | None = None


def _merge_trace(state: Mapping[str, Any], **updates: Any) -> dict[str, Any]:
    return {**dict(state.get("trace") or {}), **updates}


def _error_text(exc: BaseException) -> str:
    detail = str(exc).strip()
    name = type(exc).__name__
    return f"{name}：{detail[:240]}" if detail else name


def _recent_dialogue(
    messages: list[BaseMessage], current_message: str, limit: int
) -> list[dict[str, str]]:
    """只给分类模型有限、可读的最近对话，不带工具协议和系统提示。"""

    candidates = list(messages)
    if (
        candidates
        and isinstance(candidates[-1], HumanMessage)
        and str(candidates[-1].content) == current_message
    ):
        candidates.pop()
    if limit <= 0:
        return []
    dialogue: list[dict[str, str]] = []
    for message in reversed(candidates):
        if isinstance(message, ToolMessage) or isinstance(message, SystemMessage):
            continue
        content = message.content if isinstance(message.content, str) else ""
        if not content.strip():
            continue
        dialogue.append(
            {
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "content": content.strip()[:1200],
            }
        )
        if len(dialogue) == limit:
            break
    return list(reversed(dialogue))


def evaluate_evidence_gate(
    strategy: str,
    candidates: list[dict[str, Any]],
    diagnostics: Mapping[str, Any] | None,
    error: str | None = None,
) -> EvidenceGateDecision:
    """按现有策略口径判证据；BM25/RRF 不硬套 Cosine 或 Rerank 阈值。"""

    diagnostics = dict(diagnostics or {})
    items = [dict(item) for item in candidates]
    criterion = GATE_CRITERIA.get(strategy, "未知检索策略：无法确认证据可信度")
    if error:
        return EvidenceGateDecision(
            False,
            f"强制检索失败：{error}",
            "knowledge_retrieval_failed",
            (),
            criterion,
        )
    if strategy not in GATE_CRITERIA:
        return EvidenceGateDecision(
            False,
            "强制检索未通过证据闸：未知检索策略",
            "knowledge_gate_error",
            (),
            criterion,
        )
    if diagnostics.get("out_of_scope") is True:
        scope_reason = str(diagnostics.get("scope_reason") or "").strip()
        reason = "问题超出本店售后范围"
        if scope_reason:
            reason = f"{reason}：{scope_reason}"
        return EvidenceGateDecision(
            False,
            reason,
            "knowledge_out_of_scope",
            (),
            OUT_OF_SCOPE_CRITERION,
        )
    if not items:
        return EvidenceGateDecision(
            False,
            "强制检索未召回知识块",
            "knowledge_no_recall",
            (),
            criterion,
        )

    if strategy == "hybrid_rerank":
        if diagnostics.get("batch_eligible") is not True:
            return EvidenceGateDecision(
                False,
                "强制检索未通过证据闸：重排最高分未达到配置下限",
                "knowledge_low_score",
                (),
                criterion,
            )
        eligible = tuple(item for item in items if item.get("eligible") is True)
        if not eligible:
            return EvidenceGateDecision(
                False,
                "强制检索未通过证据闸：重排候选未达到相对下限",
                "knowledge_low_score",
                (),
                criterion,
            )
        return EvidenceGateDecision(True, "重排证据达到下限", None, eligible, criterion)

    if strategy == "dense":
        eligible = tuple(item for item in items if item.get("eligible") is True)
        if not eligible:
            return EvidenceGateDecision(
                False,
                "强制检索未通过证据闸：相似度未达到配置下限",
                "knowledge_low_score",
                (),
                criterion,
            )
        return EvidenceGateDecision(True, "相似度证据达到下限", None, eligible, criterion)

    # BM25 与 RRF 的分数不可和 Cosine/Rerank 比较；当前口径是任何检索结果都可进入。
    normalized = tuple({**item, "eligible": True} for item in items)
    return EvidenceGateDecision(True, "有检索结果，按排名策略进入", None, normalized, criterion)


def build_evidence_context(sources: list[dict[str, Any]]) -> str:
    """把强证据写成 Agent 的受控上下文，编号只在本轮有效。"""

    lines = ["本轮知识证据（只能引用以下编号）："]
    for source in sources:
        location = source.get("section_path") or source.get("category") or "未标注章节"
        lines.append(
            f"[{source['citation']}] 章节：{location}\n答案：{source['answer']}"
        )
    return "\n\n".join(lines)


def _text_content(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict)
        )
    return str(content or "")


def _stored_tool_calls(message: AIMessage) -> list[dict[str, Any]]:
    calls = []
    for call in message.tool_calls or []:
        name = str(call.get("name") or "")
        if not name:
            continue
        calls.append(
            {
                "id": str(call.get("id") or ""),
                "name": name,
                "args": call.get("args") if isinstance(call.get("args"), dict) else {},
            }
        )
    return calls


def build_audit_messages(state: Mapping[str, Any]) -> list[NewMessage]:
    """只序列化最后一条人类消息之后的成功轮消息。"""

    messages = list(state.get("messages") or [])
    start = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        None,
    )
    if start is None:
        return []
    current = messages[start:]
    rows: list[NewMessage] = []
    for message in current:
        if isinstance(message, HumanMessage):
            rows.append(NewMessage("user", _text_content(message)))
        elif isinstance(message, AIMessage):
            calls = _stored_tool_calls(message)
            content = _text_content(message)
            if content.strip() or calls:
                rows.append(
                    NewMessage(
                        "assistant", content, tool_calls=calls or None
                    )
                )
    final_answer = str(state.get("final_answer") or "").strip()
    if final_answer:
        has_final = any(
            isinstance(message, AIMessage)
            and not (message.tool_calls or [])
            and _text_content(message).strip() == final_answer
            for message in current
        )
        if not has_final:
            rows.append(NewMessage("assistant", final_answer))
    return rows


def write_successful_turn_audit(
    database: Database, state: Mapping[str, Any]
) -> AuditResult:
    """成功轮在一次事务中写审计；失败轮和缺最终回复的轮次不落库。"""

    status = str(state.get("turn_status") or "pending")
    if status != "succeeded":
        return AuditResult(False, 0, f"turn_status={status}")
    if not str(state.get("final_answer") or "").strip():
        return AuditResult(False, 0, "缺少最终回复")
    rows = build_audit_messages(state)
    if not rows or rows[0].role != "user":
        return AuditResult(False, 0, "缺少本轮用户消息")
    conversation_id = str(state["conversation_id"])
    ensure_conversation(database, conversation_id)
    ids = append_messages(database, conversation_id, rows)
    return AuditResult(True, len(rows), user_db_id=ids[0])


class WorkflowNodes:
    """唯一聊天图的确定性节点与受控副作用。"""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        knowledge: KnowledgeBase,
        coreference_model: BaseChatModel | None = None,
        intent_model: BaseChatModel | IntentClassifier | None = None,
        registry: ToolRegistry | None = None,
        tool_timeout_seconds: float = 3.0,
        tool_max_retries: int = 2,
        database: Database,
        structured_output_method: str = "function_calling",
        intent_timeout_seconds: float = 5.0,
        retrieval_timeout_seconds: float = 60.0,
        recent_message_limit: int = 6,
        settings: Settings | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.model = model
        self.coreference_model = coreference_model if coreference_model is not None else model
        self.intent_model = intent_model or model
        self.intent_classifier = (
            self.intent_model if isinstance(self.intent_model, IntentClassifier)
            else ChatIntentClassifier(self.intent_model, structured_output_method)
        )
        self.registry = registry
        self.tool_timeout_seconds = tool_timeout_seconds
        self.tool_max_retries = tool_max_retries
        self.understanding = QueryUnderstanding(model, structured_output_method)
        self.knowledge = knowledge
        self.database = database
        self.structured_output_method = structured_output_method
        self.intent_timeout_seconds = intent_timeout_seconds
        self.retrieval_timeout_seconds = retrieval_timeout_seconds
        self.recent_message_limit = recent_message_limit
        self.logger = logger or logging.getLogger("app.workflow")

    def _emit(self, event: dict[str, Any]) -> None:
        """节点在图内运行时把可控事件交给传输层；单独测试节点时静默。"""

        try:
            writer = get_stream_writer()
        except RuntimeError:
            return
        writer(event)

    def _context_dialogue(self, state: ConversationState) -> list[dict[str, str]]:
        if self.settings is not None:
            return recent_dialogue(self.settings, state)
        return _recent_dialogue(list(state.get("messages") or []), state["user_message"],
                                self.recent_message_limit)

    async def resolve_coreference(self, state: ConversationState) -> dict[str, Any]:
        """补全问题并核对订单号来源，原始消息始终保留。"""
        original = state["user_message"]
        messages = list(state.get("messages") or [])
        recent = self._context_dialogue(state)
        window = history_window(self.settings, state) if self.settings else messages
        known = recent_order_ids(window, self.recent_message_limit)
        self.logger.info("history_ctx conversation_id=%s history=%s", state.get("conversation_id", "evaluation"),
                         json.dumps(recent, ensure_ascii=False))
        for text in [original, *(item["content"] for item in recent)]:
            known.update(mentioned_order_ids(text))
        usage = state.get("token_usage")
        try:
            raw = await asyncio.wait_for(
                self.coreference_model.with_structured_output(
                    CoreferenceDecision, method=self.structured_output_method, include_raw=True,
                ).ainvoke([
                    SystemMessage(content=COREFERENCE_PROMPT),
                    HumanMessage(content=json.dumps({
                        "当前原话": original, "近期对话": recent, "近期订单号": sorted(known),
                    }, ensure_ascii=False)),
                ]), timeout=(self.settings.coreference_timeout_seconds
                             if self.settings else self.intent_timeout_seconds),
            )
            parsed = raw
            if isinstance(raw, dict) and "parsed" in raw:
                usage = accumulate_token_usage(usage, raw.get("raw"))
                parsed = raw.get("parsed")
                if parsed is None:
                    raise ValueError("指代消解解析失败")
            decision = CoreferenceDecision.model_validate(parsed)
            rejected = decision.order_id is not None and decision.order_id not in known
            query = original if rejected else decision.resolved_query
            order_id = decision.order_id if decision.about_specific_order and not rejected else None
            return {
                "resolved_query": query, "order_id": order_id,
                "about_specific_order": decision.about_specific_order,
                "token_usage": usage or accumulate_token_usage(None, None),
                "trace": _merge_trace(
                    state, user_message=original, resolved_query=query,
                    coreference_status="resolved", coreference_error=None,
                    order_id_rejected=rejected,
                ),
            }
        except Exception as exc:
            return {
                "resolved_query": original, "order_id": None, "about_specific_order": None,
                "token_usage": usage or accumulate_token_usage(None, None),
                "trace": _merge_trace(
                    state, user_message=original, resolved_query=original,
                    coreference_status="fallback", coreference_error=_error_text(exc),
                ),
            }

    async def classify_intent(self, state: ConversationState) -> dict[str, Any]:
        """执行分类器的类别和范围策略；最终失败统一进入其他。"""

        usage: TokenUsage | None = None
        started = time.monotonic()
        diagnostics = {
            **self.intent_classifier.diagnostics,
            "intent_actual_model": None,
            "intent_probabilities": None,
            "intent_cost": None,
            "intent_scope_probability": None,
            "intent_scope_action": None,
            "intent_candidate": None,
            "intent_candidate_confidence": None,
            "intent_confidence_source": None,
            "intent_fallback_used": False,
            "intent_fallback_model": None,
            "intent_primary_error": None,
        }
        recent = self._context_dialogue(state)
        from ..tools.ticket_request import ticket_request_state
        requested = ticket_request_state(state.get("ticket_requested", False), state["user_message"])
        try:
            pending = self.intent_classifier.classify(
                state.get("resolved_query") or state["user_message"], recent,
            )
            # 范围分类器逐阶段限时，避免外层总限时抢先取消而丢失主判用量。
            response = (await pending if diagnostics["intent_backend"] == "jev_scope"
                        else await asyncio.wait_for(pending, timeout=self.intent_timeout_seconds))
            diagnostics.update(response.diagnostics)
            usage = self._intent_usage(state, response.usage)
            decision = response.decision
            intent = IntentLabel(decision.intent)
            if diagnostics.get("intent_scope_action") == "reject_scope":
                requested = False
            if requested:
                intent = IntentLabel.HUMAN
            route = route_for_intent(intent)
        except TimeoutError:
            return self._intent_failure(
                state, "意图分类超时", usage, diagnostics, started,
            )
        except Exception as exc:
            if isinstance(exc, IntentClassificationError):
                usage = self._intent_usage(state, exc.usage)
                diagnostics.update(exc.diagnostics)
            return self._intent_failure(
                state, f"意图分类失败：{_error_text(exc)}", usage, diagnostics, started,
            )
        diagnostics["intent_elapsed_ms"] = (time.monotonic() - started) * 1000

        result: dict[str, Any] = {
            "ticket_requested": requested,
            "intent": intent.value,
            "intent_confidence": decision.confidence,
            "route": route.value,
            "trace": _merge_trace(
                state,
                intent=intent.value,
                intent_confidence=decision.confidence,
                route=route.value,
                intent_status="classified",
                intent_error=None,
                **diagnostics,
            ),
        }
        if usage is not None:
            result["token_usage"] = usage
            result["trace"]["token_usage"] = usage
        return result

    @staticmethod
    def _intent_usage(state: ConversationState, current: TokenUsage | None) -> TokenUsage | None:
        if current is None:
            return None
        previous = state.get("token_usage") or {}
        return {key: previous.get(key, 0) + value for key, value in current.items()}

    def _intent_failure(self, state, reason, usage, diagnostics, started):
        result = self._intent_fallback(state, reason, usage)
        result["trace"].update(
            diagnostics, intent_elapsed_ms=(time.monotonic() - started) * 1000,
        )
        return result

    def _intent_fallback(
        self,
        state: ConversationState,
        reason: str,
        usage: TokenUsage | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "intent": IntentLabel.OTHER.value,
            "intent_confidence": None,
            "route": ExitRoute.SCRIPT_REPLY.value,
            "trace": _merge_trace(
                state,
                intent=IntentLabel.OTHER.value,
                intent_confidence=None,
                route=ExitRoute.SCRIPT_REPLY.value,
                intent_status="fallback",
                intent_error=reason,
            ),
        }
        if usage is not None:
            result["token_usage"] = usage
            result["trace"]["token_usage"] = usage
        return result

    def route_after_intent(self, state: ConversationState) -> str:
        """条件边只读取已经校验并常量映射过的出口。"""

        route = str(state.get("route") or ExitRoute.SCRIPT_REPLY.value)
        return route if route in {item.value for item in ExitRoute} else ExitRoute.SCRIPT_REPLY.value

    async def fetch_order(self, state: ConversationState) -> dict[str, Any]:
        """缺单号时只读列单并暂停；恢复后才执行一次订单查询。"""
        if not state.get("about_specific_order"):
            return {"trace": _merge_trace(state, order_fetch="skipped")}
        order_id = state.get("order_id")
        mode = "provided"
        if not order_id:
            orders = await asyncio.to_thread(list_customer_orders, state["customer_id"])
            cards = [
                {key: order[key] for key in ("order_id", "product_name", "sku", "amount", "status")}
                for order in orders
            ]
            selected = interrupt({"type": "select_order", "orders": cards})
            if not isinstance(selected, str) or selected not in {order["order_id"] for order in cards}:
                raise ValueError("所选订单不在本次订单列表中")
            order_id = selected
            mode = "selected"
        if self.registry is None:
            raise RuntimeError("退款售后缺少工具注册表")
        call = {"name": "query_order", "args": {"order_id": order_id}, "id": f"order_{uuid4().hex}"}
        self._emit({"kind": "tool_start", **call, "label": "查订单"})
        outcome = await execute_tool(
            self.registry, call,
            ToolContext(self.database, state["conversation_id"], self.knowledge),
            self.tool_timeout_seconds, self.tool_max_retries,
        )
        self._emit({"kind": "tool_end", "id": call["id"], "name": "query_order",
                    "ok": outcome.ok, "attempts": outcome.attempts})
        if not outcome.ok:
            raise RuntimeError("订单查询失败")
        return {
            "order_id": order_id, "order_data": outcome.data,
            "messages": [
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(content=outcome.as_tool_content(), tool_call_id=call["id"]),
            ],
            "trace": _merge_trace(state, order_fetch=mode, order_id=order_id),
        }

    async def retrieve_policy(self, state: ConversationState) -> dict[str, Any]:
        """扩写一次后强制多查询检索；扩写故障只退回原查询。"""
        query = state.get("resolved_query") or state["user_message"]
        usage = state.get("token_usage")
        queries: list[str] = []
        status, error = "expanded", None
        try:
            raw = await asyncio.wait_for(
                self.understanding.expand_queries(query, state.get("order_data")),
                timeout=self.retrieval_timeout_seconds,
            )
            usage = accumulate_token_usage(usage, raw.get("raw"))
            plan = QueryExpansion.model_validate(raw.get("parsed"))
            queries = plan.queries
        except Exception as exc:
            status, error = "fallback", _error_text(exc)
        result = await self._retrieve(state, queries=queries)
        result.update(expanded_queries=queries, token_usage=usage or accumulate_token_usage(None, None))
        result["trace"].update(expanded_queries=queries, expansion_status=status, expansion_error=error)
        return result

    async def force_knowledge_retrieval(self, state: ConversationState) -> dict[str, Any]:
        return await self._retrieve(state)

    async def _retrieve(
        self, state: ConversationState, *, queries: list[str] | None = None,
    ) -> dict[str, Any]:
        """两条证据路径共用超时、诊断和证据闸输入。"""

        strategy = getattr(self.knowledge, "strategy", "unknown")
        candidates: list[dict[str, Any]] = []
        diagnostics: dict[str, Any] = {}
        error: str | None = None
        self._emit({"kind": "progress_start", "id": "knowledge", "label": "查找相关知识"})
        try:
            search = (self.knowledge.search_with_diagnostics if queries is None
                      else self.knowledge.search_multi_with_diagnostics)
            query = state.get("resolved_query") or state["user_message"]
            args = (query,) if queries is None else (query, queries)
            report = await asyncio.wait_for(
                asyncio.to_thread(search, *args),
                timeout=self.retrieval_timeout_seconds,
            )
            candidates = [dict(item) for item in report["results"]]
            diagnostics = dict(report["diagnostics"])
            if queries is not None:
                diagnostics.update(out_of_scope=False, scope_reason=None)
        except TimeoutError:
            error = "知识检索超时"
        except Exception as exc:
            error = _error_text(exc)

        self._emit({"kind": "progress_end", "id": "knowledge", "ok": error is None,
                    "result": "未找到相关知识" if not candidates and error is None else None})

        candidate_scores = [
            float(item["score"])
            for item in candidates
            if isinstance(item.get("score"), (int, float))
        ]
        best_score = diagnostics.get("best_score")
        if best_score is None and candidate_scores:
            best_score = max(candidate_scores)
        retrieval_trace = {
            "strategy": strategy,
            "score_type": getattr(self.knowledge, "score_type", "unknown"),
            "best_score": best_score,
            "candidate_scores": candidate_scores,
            "batch_min_score": diagnostics.get("batch_min_score"),
            "batch_eligible": diagnostics.get("batch_eligible"),
            "out_of_scope": diagnostics.get("out_of_scope"),
            "scope_reason": diagnostics.get("scope_reason"),
            "candidate_count": len(candidates),
            "error": error,
        }
        return {
            "retrieval_candidates": candidates,
            "retrieval_diagnostics": {**diagnostics, "error": error},
            "evidence": [],
            "evidence_context": "",
            "evidence_strength": None,
            "trace": _merge_trace(
                state, forced_rag=True, retrieval=retrieval_trace
            ),
        }

    async def knowledge_evidence_gate(
        self, state: ConversationState
    ) -> dict[str, Any]:
        """强证据分配引用；弱证据不进 Agent、不发送引用，并写问题池。"""

        strategy = str(
            (state.get("trace") or {}).get("retrieval", {}).get("strategy")
            or getattr(self.knowledge, "strategy", "unknown")
        )
        diagnostics = dict(state.get("retrieval_diagnostics") or {})
        decision = evaluate_evidence_gate(
            strategy,
            list(state.get("retrieval_candidates") or []),
            diagnostics,
            error=diagnostics.get("error"),
        )
        entry_point = "retrieval_low_conf"
        confidence_trace = {}
        selfcheck_trace = {"outcome": "not_run"}
        selfcheck_error = False
        partial_missing = []
        threshold = getattr(self.settings, "evidence_confidence_threshold", None)
        if strategy == "hybrid_rerank" and threshold is not None and not diagnostics.get("error") and not diagnostics.get("out_of_scope"):
            from ..flywheel.confidence import compute_evidence_confidence
            candidates = list(state.get("retrieval_candidates") or [])
            confidence = compute_evidence_confidence(candidates, getattr(self.knowledge, "rerank_min_score", .05))
            confidence_trace = {"score": confidence.score, "threshold": threshold, **confidence.signals}
            passed = bool(candidates) and confidence.score >= threshold
            decision = EvidenceGateDecision(passed, json.dumps(confidence_trace, ensure_ascii=False), None if passed else "knowledge_weak_evidence", tuple({**item, "eligible": True} for item in candidates if float(item.get("score", 0)) >= max(.02, confidence.signals["top1_score"]*.1)) if passed else (), "ch09 calibrated confidence")
        if decision.passed and getattr(self.settings, "evidence_selfcheck", False):
            from ..flywheel.selfcheck import check_sufficient
            try:
                args = (self.model, state.get("resolved_query") or state["user_message"],
                        list(decision.candidates), self.structured_output_method)
                if state.get("route") == ExitRoute.REFUND.value:
                    args += (state.get("order_data"),)
                sufficient = await asyncio.wait_for(check_sufficient(*args), timeout=self.retrieval_timeout_seconds)
                if sufficient.outcome == "partial":
                    ids = set(sufficient.source_ids)
                    valid = {item.get("id") for item in decision.candidates}
                    if not ids or not ids <= valid or not sufficient.missing:
                        raise ValueError("部分回答的证据或待补信息无效")
                    partial_missing = sufficient.missing
                    entry_point = "self_check"
                    decision = EvidenceGateDecision(True, sufficient.reason, None,
                        tuple(item for item in decision.candidates if item.get("id") in ids), decision.criterion)
                selfcheck_trace = {"outcome": sufficient.outcome, "reason": sufficient.reason,
                                   "missing": sufficient.missing,
                                   "source_ids": sufficient.source_ids,
                                   "order_confirmation_required": sufficient.order_confirmation_required,
                                   "refund_eligibility_confirmed": sufficient.refund_eligibility_confirmed}
            except Exception as exc:
                selfcheck_error = True
                selfcheck_trace = {"outcome": "error", "error_type": type(exc).__name__}
                decision = EvidenceGateDecision(False, "证据充分性检查暂时不可用", "knowledge_self_check_error", (), decision.criterion)
            if not selfcheck_error and sufficient.outcome == "insufficient":
                entry_point = "self_check"
                decision = EvidenceGateDecision(False, sufficient.reason, "knowledge_self_check", (), decision.criterion)
        sources = (
            citation_sources(list(decision.candidates)) if decision.passed else []
        )
        if decision.passed and not sources:
            decision = EvidenceGateDecision(
                False,
                "强制检索结果缺少可引用的知识块",
                "knowledge_no_recall",
                (),
                decision.criterion,
            )

        retrieval = dict((state.get("trace") or {}).get("retrieval") or {})
        gate_trace = {
            "applied": True,
            "confidence": confidence_trace,
            "passed": decision.passed,
            "reason": decision.reason,
            "criterion": decision.criterion,
            "strategy": strategy,
            "best_score": retrieval.get("best_score"),
            "candidate_scores": retrieval.get("candidate_scores", []),
            "batch_min_score": retrieval.get("batch_min_score"),
            "batch_eligible": retrieval.get("batch_eligible"),
            "out_of_scope": diagnostics.get("out_of_scope"),
            "scope_reason": diagnostics.get("scope_reason"),
            "eligible_count": len(sources),
            "self_check": selfcheck_trace,
        }
        trace = _merge_trace(state, evidence_gate=gate_trace)
        if (not decision.passed and not selfcheck_error) or (decision.passed and "knowledge" in partial_missing):
            conversation_id = state["conversation_id"]
            await asyncio.to_thread(
                ensure_conversation, self.database, conversation_id
            )
            await asyncio.to_thread(
                record_low_confidence,
                self.database,
                state["user_message"],
                conversation_id,
                entry_point,
                decision.reason,
                list(state.get("retrieval_candidates") or [])[:getattr(self.settings, "retrieved_snapshot_size", 3)],
                state.get("turn_id"),
            )
            trace["low_confidence"] = {
                "entry_point": entry_point,
                "reason": decision.reason,
            }
        if not decision.passed:
            return {
                "evidence": [],
                "evidence_context": "",
                "evidence_strength": "weak",
                "sources": [],
                "stop_reason": decision.stop_reason,
                "trace": trace,
            }

        self._emit({"kind": "sources", "sources": sources})
        return {
            "evidence": sources,
            "evidence_context": build_evidence_context(sources),
            "evidence_strength": "strong",
            "sources": sources,
            "stop_reason": None,
            "trace": trace,
        }

    def route_after_evidence(self, state: ConversationState) -> str:
        return "agent" if state.get("evidence_strength") == "strong" else "fallback"

    def complaint_reply(self, state: ConversationState) -> dict[str, Any]:
        """投诉只用固定安抚话术和两个建议，不生成、不自动转接或建单。"""

        actions = [dict(action) for action in COMPLAINT_ACTIONS]
        return self._fixed_response(
            state,
            COMPLAINT_REPLY,
            "complaint_fixed_reply",
            actions,
            clear_evidence=True,
        )

    def script_reply(self, state: ConversationState) -> dict[str, Any]:
        """闲聊引回售后；明确超出范围的说明不受理，其余含糊问题请顾客说具体些。"""

        if state.get("intent") != IntentLabel.OTHER.value:
            text, reason = SMALL_TALK_REPLY, "small_talk_fixed_reply"
        elif (state.get("trace") or {}).get("intent_scope_action") == "reject_scope":
            text, reason = SCOPE_FALLBACK, "out_of_scope_fixed_reply"
        else:
            text, reason = OTHER_REPLY, "other_fixed_reply"
        return self._fixed_response(state, text, reason, [], clear_evidence=True)

    def fallback_reply(self, state: ConversationState) -> dict[str, Any]:
        """弱证据或 Agent 失败时统一兜底，正文不带任何引用。"""

        stop_reason = state.get("stop_reason") or "fallback"
        text = (
            SCOPE_FALLBACK
            if stop_reason == "knowledge_out_of_scope"
            else "证据检查暂时不可用，请稍后重试。"
            if stop_reason == "knowledge_self_check_error"
            else REFUND_EVIDENCE_FALLBACK
            if state.get("route") == ExitRoute.REFUND.value
            else EVIDENCE_FALLBACK
        )
        return self._fixed_response(
            state,
            text,
            stop_reason,
            [],
            clear_evidence=True,
            evidence_strength="weak",
        )

    def _fixed_response(
        self,
        state: ConversationState,
        text: str,
        stop_reason: str,
        actions: list[dict[str, Any]],
        *,
        clear_evidence: bool,
        evidence_strength: str | None = None,
        prefix_messages: list[Any] | None = None,
    ) -> dict[str, Any]:
        self._emit({"kind": "token", "text": text, "origin": "fixed"})
        result: dict[str, Any] = {
            "final_answer": text,
            "turn_status": "succeeded",
            "stop_reason": stop_reason,
            "action_suggestions": actions,
            "messages": [*(prefix_messages or []), AIMessage(content=text)],
            "trace": _merge_trace(
                state,
                stop_reason=stop_reason,
                action_suggestions=actions,
            ),
        }
        if clear_evidence:
            result.update(evidence=[], evidence_context="", sources=[])
        if clear_evidence and evidence_strength is None:
            result["evidence_strength"] = None
        elif evidence_strength is not None:
            result["evidence_strength"] = evidence_strength
        return result

    async def trace_turn(self, state: ConversationState) -> dict[str, Any]:
        """写可检索的结构化 trace，并显式标记 forced_rag 是否发生。"""

        previous = dict(state.get("trace") or {})
        retrieval = dict(previous.get("retrieval") or {})
        evidence_gate = dict(previous.get("evidence_gate") or {})
        if not evidence_gate:
            evidence_gate = {"applied": False, "passed": None}
        agent_steps = int(state.get("agent_steps") or 0)
        agent_tools = list(previous.get("agent_tools") or [])
        token_usage = dict(state.get("token_usage") or {})
        action_suggestions = list(state.get("action_suggestions") or [])
        trace = _merge_trace(
            state,
            user_message=state["user_message"],
            resolved_query=state.get("resolved_query"),
            intent_confidence=state.get("intent_confidence"),
            expanded_queries=state.get("expanded_queries", []),
            order_id=state.get("order_id"),
            intent=state.get("intent"),
            route=state.get("route"),
            forced_rag=bool(previous.get("forced_rag", False)),
            retrieval=retrieval,
            retrieval_strategy=retrieval.get("strategy"),
            retrieval_scores=retrieval.get("candidate_scores", []),
            retrieval_best_score=retrieval.get("best_score"),
            evidence_gate=evidence_gate,
            gate=evidence_gate,
            agent_steps=agent_steps,
            agent_tools=agent_tools,
            token_usage=token_usage,
            stop_reason=state.get("stop_reason"),
            action_suggestions=action_suggestions,
            turn_status=state.get("turn_status"),
        )
        payload = {
            "event": "workflow_trace",
            "conversation_id": state["conversation_id"],
            "user_message": state["user_message"],
            "resolved_query": state.get("resolved_query"),
            "intent_confidence": state.get("intent_confidence"),
            "expanded_queries": state.get("expanded_queries", []),
            "order_fetch": trace.get("order_fetch"),
            "coreference_status": trace.get("coreference_status"),
            "coreference_error": trace.get("coreference_error"),
            "expansion_status": trace.get("expansion_status"),
            "expansion_error": trace.get("expansion_error"),
            "intent": trace["intent"],
            "intent_status": trace.get("intent_status"),
            "intent_error": trace.get("intent_error"),
            "intent_backend": trace.get("intent_backend"),
            "intent_request_model": trace.get("intent_request_model"),
            "intent_actual_model": trace.get("intent_actual_model"),
            "intent_probabilities": trace.get("intent_probabilities"),
            "intent_elapsed_ms": trace.get("intent_elapsed_ms"),
            "intent_cost": trace.get("intent_cost"),
            "intent_scope_probability": trace.get("intent_scope_probability"),
            "intent_scope_action": trace.get("intent_scope_action"),
            "intent_candidate": trace.get("intent_candidate"),
            "intent_candidate_confidence": trace.get("intent_candidate_confidence"),
            "intent_confidence_source": trace.get("intent_confidence_source"),
            "intent_fallback_used": trace.get("intent_fallback_used"),
            "intent_fallback_model": trace.get("intent_fallback_model"),
            "intent_primary_error": trace.get("intent_primary_error"),
            "route": trace["route"],
            "forced_rag": trace["forced_rag"],
            "retrieval": retrieval,
            "retrieval_strategy": trace["retrieval_strategy"],
            "retrieval_scores": trace["retrieval_scores"],
            "retrieval_best_score": trace["retrieval_best_score"],
            "evidence_gate": evidence_gate,
            "gate": trace["gate"],
            "agent_steps": agent_steps,
            "agent_tools": agent_tools,
            "token_usage": token_usage,
            "low_confidence": trace.get("low_confidence"),
            "stop_reason": trace["stop_reason"],
            "action_suggestions": action_suggestions,
            "turn_status": trace["turn_status"],
        }
        self.logger.info(json.dumps(payload, ensure_ascii=False))
        return {"trace": trace}

    async def audit_turn(self, state: ConversationState) -> dict[str, Any]:
        """只在成功轮写 MySQL 消息审计，并把结果记入 trace。"""

        result = await asyncio.to_thread(
            write_successful_turn_audit, self.database, state
        )
        audit = {
            "written": result.written,
            "message_count": result.message_count,
            "reason": result.reason,
        }
        if state.get("turn_status") == "succeeded" and not result.written:
            raise RuntimeError(f"本轮消息审计未写入：{result.reason or '未知原因'}")
        update: dict[str, Any] = {"trace": _merge_trace(state, audit=audit)}
        if result.user_db_id is not None:
            user = next(message for message in reversed(state["messages"])
                        if isinstance(message, HumanMessage))
            update["messages"] = [user.model_copy(update={
                "additional_kwargs": {**user.additional_kwargs, "db_id": result.user_db_id},
            })]
        from ..flywheel.service import save_turn
        await asyncio.to_thread(save_turn, self.database, state)
        return update
