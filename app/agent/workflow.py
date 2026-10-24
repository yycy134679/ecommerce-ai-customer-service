"""第五章确定性 Workflow 节点：意图分流、知识证据闸、固定回复与审计。"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal, Mapping

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.config import get_stream_writer
from pydantic import BaseModel, ConfigDict

from ..db.database import Database
from ..knowledge.answering import citation_sources, record_low_confidence
from ..knowledge.retrieval import KnowledgeBase
from ..repositories.conversations import ensure_conversation
from ..repositories.messages import NewMessage, append_messages
from .state import ConversationState, TokenUsage
from .usage import accumulate_token_usage


class IntentLabel(str, Enum):
    """意图分类模型允许返回的七个单标签。"""

    LOGISTICS = "物流"
    ORDER = "订单"
    PRODUCT = "商品咨询"
    REFUND = "退款退货"
    AFTER_SALES = "售后"
    COMPLAINT = "投诉"
    SMALL_TALK = "闲聊"


class ExitRoute(str, Enum):
    """七类意图只能进入的四个固定出口。"""

    KNOWLEDGE = "知识类"
    BUSINESS_DATA = "业务数据类"
    COMPLAINT = "投诉"
    SMALL_TALK = "闲聊"


INTENT_TO_ROUTE: Mapping[IntentLabel, ExitRoute] = MappingProxyType(
    {
        IntentLabel.LOGISTICS: ExitRoute.BUSINESS_DATA,
        IntentLabel.ORDER: ExitRoute.BUSINESS_DATA,
        IntentLabel.PRODUCT: ExitRoute.KNOWLEDGE,
        IntentLabel.REFUND: ExitRoute.KNOWLEDGE,
        IntentLabel.AFTER_SALES: ExitRoute.BUSINESS_DATA,
        IntentLabel.COMPLAINT: ExitRoute.COMPLAINT,
        IntentLabel.SMALL_TALK: ExitRoute.SMALL_TALK,
    }
)


def route_for_intent(intent: str | IntentLabel) -> ExitRoute:
    """只接受七类白名单；模型输出没有机会新增第五个出口。"""

    label = intent if isinstance(intent, IntentLabel) else IntentLabel(intent)
    return INTENT_TO_ROUTE[label]


class IntentDecision(BaseModel):
    """分类模型唯一允许输出的内容；出口不在模型 schema 里。"""

    model_config = ConfigDict(extra="forbid")
    intent: Literal[
        "物流",
        "订单",
        "商品咨询",
        "退款退货",
        "售后",
        "投诉",
        "闲聊",
    ]


INTENT_PROMPT = """判断顾客本轮唯一的主意图，只能返回 intent 字段。
可选值：物流、订单、商品咨询、退款退货、售后、投诉、闲聊。
综合本轮原话和少量近期对话理解“这个”“那款”等追问，但不要改写原话，也不要补出顾客没有提供的信息。
当前话有明确投诉时选投诉；只是询问政策、规格或办理规则时选知识类意图。
不能返回出口、置信度或其它字段。"""

ROUTE_BUSINESS_DATA = ExitRoute.BUSINESS_DATA.value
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
EVIDENCE_FALLBACK = (
    "当前没有足够可靠的依据回答这个问题，我无法确认。"
    "你可以补充商品型号或具体情况，我会按补充信息继续查询。"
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


def passthrough_coreference(message: str) -> str:
    """本章不做指代改写；保留顾客原话，后续节点只看原话。"""

    return message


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
        elif isinstance(message, ToolMessage):
            rows.append(
                NewMessage(
                    "tool",
                    _text_content(message),
                    tool_call_id=message.tool_call_id,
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
    append_messages(database, conversation_id, rows)
    return AuditResult(True, len(rows))


class WorkflowNodes:
    """确定性节点集合；由 T6 绑定到 StateGraph，不在本卡组装业务图。"""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        knowledge: KnowledgeBase,
        database: Database,
        structured_output_method: str = "function_calling",
        intent_timeout_seconds: float = 5.0,
        retrieval_timeout_seconds: float = 60.0,
        recent_message_limit: int = 6,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model = model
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

    def resolve_coreference(self, state: ConversationState) -> dict[str, Any]:
        """透传原话；不调用任何模型，也不改写 message。"""

        passthrough_coreference(state["user_message"])
        return {
            "trace": _merge_trace(state, coreference="passthrough"),
        }

    async def classify_intent(self, state: ConversationState) -> dict[str, Any]:
        """七类单选；任何无效输出、异常或超时都安全落到业务数据出口。"""

        usage: TokenUsage | None = None
        recent = _recent_dialogue(
            list(state.get("messages") or []),
            state["user_message"],
            self.recent_message_limit,
        )
        try:
            raw = await asyncio.wait_for(
                self.model.with_structured_output(
                    IntentDecision,
                    method=self.structured_output_method,
                    include_raw=True,
                ).ainvoke(
                    [
                        SystemMessage(content=INTENT_PROMPT),
                        HumanMessage(
                            content=json.dumps(
                                {
                                    "当前原话": state["user_message"],
                                    "近期对话": recent,
                                },
                                ensure_ascii=False,
                            )
                        ),
                    ]
                ),
                timeout=self.intent_timeout_seconds,
            )
            if isinstance(raw, dict) and "parsed" in raw:
                raw_message = raw.get("raw")
                if isinstance(raw_message, BaseMessage):
                    usage = accumulate_token_usage(
                        state.get("token_usage"), raw_message
                    )
                parsed = raw.get("parsed")
                if parsed is None:
                    raise ValueError(
                        f"意图分类解析失败：{raw.get('parsing_error') or '未知错误'}"
                    )
            else:
                parsed = raw
            decision = (
                parsed
                if isinstance(parsed, IntentDecision)
                else IntentDecision.model_validate(parsed)
            )
            intent = IntentLabel(decision.intent)
            route = route_for_intent(intent)
        except TimeoutError:
            reason = "意图分类超时"
            return self._intent_fallback(state, reason, usage)
        except Exception as exc:
            return self._intent_fallback(
                state,
                f"意图分类失败：{_error_text(exc)}",
                usage,
            )

        result: dict[str, Any] = {
            "intent": intent.value,
            "route": route.value,
            "trace": _merge_trace(
                state,
                intent=intent.value,
                route=route.value,
                intent_status="classified",
                intent_error=None,
            ),
        }
        if usage is not None:
            result["token_usage"] = usage
            result["trace"]["token_usage"] = usage
        return result

    def _intent_fallback(
        self,
        state: ConversationState,
        reason: str,
        usage: TokenUsage | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "intent": None,
            "route": ROUTE_BUSINESS_DATA,
            "trace": _merge_trace(
                state,
                intent=None,
                route=ROUTE_BUSINESS_DATA,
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

        route = str(state.get("route") or ROUTE_BUSINESS_DATA)
        return route if route in {item.value for item in ExitRoute} else ROUTE_BUSINESS_DATA

    async def force_knowledge_retrieval(
        self, state: ConversationState
    ) -> dict[str, Any]:
        """知识类必经节点；复用 KnowledgeBase 的查询理解、召回与重排。"""

        strategy = getattr(self.knowledge, "strategy", "unknown")
        candidates: list[dict[str, Any]] = []
        diagnostics: dict[str, Any] = {}
        error: str | None = None
        try:
            report = await asyncio.wait_for(
                asyncio.to_thread(
                    self.knowledge.search_with_diagnostics, state["user_message"]
                ),
                timeout=self.retrieval_timeout_seconds,
            )
            candidates = [dict(item) for item in report["results"]]
            diagnostics = dict(report["diagnostics"])
        except TimeoutError:
            error = "知识检索超时"
        except Exception as exc:
            error = _error_text(exc)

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
        }
        trace = _merge_trace(state, evidence_gate=gate_trace)
        if not decision.passed:
            conversation_id = state["conversation_id"]
            await asyncio.to_thread(
                ensure_conversation, self.database, conversation_id
            )
            await asyncio.to_thread(
                record_low_confidence,
                self.database,
                state["user_message"],
                conversation_id,
                WORKFLOW_ENTRY,
                decision.reason,
            )
            trace["low_confidence"] = {
                "entry_point": WORKFLOW_ENTRY,
                "reason": decision.reason,
            }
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

    def small_talk_reply(self, state: ConversationState) -> dict[str, Any]:
        """闲聊在分类后直接返回固定话术，不再发生生成调用。"""

        return self._fixed_response(
            state,
            SMALL_TALK_REPLY,
            "small_talk_fixed_reply",
            [],
            clear_evidence=True,
        )

    def fallback_reply(self, state: ConversationState) -> dict[str, Any]:
        """弱证据或 Agent 失败时统一兜底，正文不带任何引用。"""

        stop_reason = state.get("stop_reason") or "fallback"
        messages = list(state.get("messages") or [])
        turn_start = next(
            (
                index
                for index in range(len(messages) - 1, -1, -1)
                if isinstance(messages[index], HumanMessage)
            ),
            0,
        )
        result_ids = {
            message.tool_call_id
            for message in messages[turn_start:]
            if isinstance(message, ToolMessage) and message.tool_call_id
        }
        removals = [
            RemoveMessage(id=message.id)
            for message in messages[turn_start:]
            if isinstance(message, AIMessage)
            and message.id
            and any(
                str(call.get("id") or "") not in result_ids
                for call in (message.tool_calls or [])
            )
        ]
        text = (
            SCOPE_FALLBACK
            if stop_reason == "knowledge_out_of_scope"
            else EVIDENCE_FALLBACK
        )
        return self._fixed_response(
            state,
            text,
            stop_reason,
            [],
            clear_evidence=True,
            evidence_strength="weak",
            prefix_messages=removals,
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
            "intent": trace["intent"],
            "intent_status": trace.get("intent_status"),
            "intent_error": trace.get("intent_error"),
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
        return {
            "trace": _merge_trace(state, audit=audit),
        }
