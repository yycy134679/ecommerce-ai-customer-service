"""确定性 Workflow：查询理解、九类分流、退款售后、证据闸和审计。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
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
from ..tools.business import PRODUCTS, list_customer_orders, owns_demo_order
from ..tools.executor import ToolContext, execute_tool
from ..tools.registry import ToolRegistry
from .intent import (
    ChatIntentClassifier, IntentClassifier, IntentClassificationError,
    IntentDecision, IntentLabel, INTENT_PROMPT,
)
from .query import (
    COREFERENCE_PROMPT, CoreferenceDecision, explicit_selected_order_id,
    is_order_selection, mentioned_order_ids, mentioned_product_models,
    mentioned_product_models_ordered, recent_order_ids,
)
from .refund import (
    build_refund_case, finalize_refund_case, model_refund_case, refund_order_from_history,
    request_kind,
)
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


def product_catalog_query(text: str) -> bool:
    """只有价格和库存这类商品数据问题才绕过知识证据闸；规格、政策和混合问题仍走知识。"""

    if not re.search(r"(?:价格|价钱|售价|多少钱|报价|库存|有货|现货|缺货|剩余|货量)", text):
        return False
    if re.search(
        r"(?:规格|型号|参数|尺寸|容量|净含量|重量|材质|颜色|功能|性能|功率|噪音|过滤|续航|"
        r"兼容|安装|使用|维护|清洗|耗材|说明书|保修|退换|"
        r"退货|退款|运费|发货|物流|配送|发票|优惠|活动|价保|政策|质量|故障|破损|售后|"
        r"积分|会员|等级|权益|抵扣|抵用|"
        r"区别|对比|推荐|介绍|怎么样|好用|适合|赠品|促销|包邮|到货|适用|寿命|安全)",
        text,
    ):
        return False
    return True


WORKFLOW_ENTRY = "workflow_forced_rag"

COMPLAINT_REPLY = "抱歉让你有这样的体验。你可以选择转人工演示，或建工单记录问题。"
COMPLAINT_ACTIONS = (
    {"type": "transfer_human", "label": "转人工演示"},
    {"type": "create_ticket", "label": "建工单"},
)
GREETING_REPLY = "你好！我是 MewHelp 售后客服，可以帮你查询订单、物流和售后问题。"
THANKS_REPLY = "不客气，有其他订单或售后问题可以继续问我。"
SMALL_TALK_REPLY = "我是 MewHelp 售后客服，可以帮你查询订单、物流和售后问题。"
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


def _needs_order_logistics(
    intent: str | None, order_data: Mapping[str, Any] | None
) -> bool:
    """订单状态本身不能证明签收，已有运单时补查本轮物流。"""

    if intent == IntentLabel.LOGISTICS.value:
        return True
    if intent != IntentLabel.REFUND.value or not isinstance(order_data, Mapping):
        return False
    status = order_data.get("status")
    return status in {"已付款", "待发货", "待付款"} or (
        status == "已发货" and bool(order_data.get("tracking_no"))
    )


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


def small_talk_kind(text: str) -> str | None:
    """只识别完整问候或致谢；带业务内容的话继续交给意图分类。"""

    normalized = text.strip().strip(" \t\r\n，。！？!?~～…")
    if re.fullmatch(
        r"(?:你好|您好|嗨|哈喽|hello|hi|早上好|上午好|中午好|下午好|晚上好|在吗|有人吗)"
        r"(?:呀|啊|呢|哦|哈|啦|了|客服|小喵){0,3}",
        normalized,
        flags=re.IGNORECASE,
    ):
        return "greeting"
    if re.fullmatch(
        r"(?:谢谢|谢谢你|谢谢您|多谢|感谢|感谢你|感谢您|辛苦了|thx|thanks)"
        r"(?:啦|了|呀|啊|哈|哦|您|你|客服|小喵){0,3}",
        normalized,
        flags=re.IGNORECASE,
    ):
        return "thanks"
    return None


def fixed_small_talk_reply(text: str) -> tuple[str, str] | None:
    kind = small_talk_kind(text)
    if kind == "greeting":
        return GREETING_REPLY, "greeting_fixed_reply"
    if kind == "thanks":
        return THANKS_REPLY, "thanks_fixed_reply"
    return None


def looks_like_refund_followup(text: str) -> bool:
    """顾客补充已购商品的收货或状态时，延续上一笔退款售后事实。"""

    if re.search(r"(?:物流|快递|配送|发票|订单状态|价格|库存|介绍|推荐)", text):
        return False
    if re.search(r"收到(?:你的|您的)?(?:回答|回复|消息)", text):
        return False
    return bool(re.search(
        r"(?:收到|签收|未收到|拆封|拆开|完好|损坏|破损|划痕|影响二次销售|质量问题|故障|用过|穿过|洗过)",
        text,
    ))


def _known_product_models(state: Mapping[str, Any]) -> set[str]:
    found = mentioned_product_models(state.get("resolved_query") or state.get("user_message") or "")
    if found:
        return found
    for message in reversed(list(state.get("messages") or [])):
        if isinstance(message, HumanMessage):
            found.update(mentioned_product_models(str(message.content)))
            if found:
                break
    return found


ORDINAL_VALUES = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _ordinal_index(text: str) -> int | None:
    match = re.search(r"第\s*([一二两三四五六七八九十\d]+)\s*(?:个|款|台|件|种)", text)
    if match is None:
        return None
    value = match.group(1)
    if value.isdigit():
        return int(value) - 1
    return ORDINAL_VALUES.get(value, 0) - 1 if value in ORDINAL_VALUES else None


def _expand_product_reference(text: str, models: list[str], ordinal: int | None) -> str:
    if ordinal is not None and 0 <= ordinal < len(models):
        return re.sub(
            r"第\s*[一二两三四五六七八九十\d]+\s*(?:个|款|台|件|种)",
            models[ordinal], text, count=1,
        )
    joined = "、".join(models)
    replaced = re.sub(r"(?:它们|这两款|两者|两款|这几个|这些)", joined, text, count=1)
    return replaced if replaced != text else f"{joined}：{text}"


def bind_order_to_query(query: str, order_id: str, order_data: Mapping[str, Any] | None) -> str:
    """把选定的订单写入完整问题，避免自评和生成继续看到原来的歧义问法。"""
    product = ""
    if isinstance(order_data, Mapping):
        product = str(order_data.get("product_name") or order_data.get("product") or "")
    label = f"订单 {order_id}" + (f"（{product}）" if product else "")
    replaced = re.sub(r"(?:它(?!们)|这单|那单|这笔|那笔|这个订单|那个订单)", label, query, count=1)
    return replaced if replaced != query else f"{label}：{query}"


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
    """只序列化最后一条人类消息之后的成功轮消息，助手正文保留原始首尾空白。"""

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
    final_answer = str(state.get("final_answer") or "")
    if final_answer.strip():
        has_final = any(
            isinstance(message, AIMessage)
            and not (message.tool_calls or [])
            and _text_content(message).strip() == final_answer.strip()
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
            # 多个订单都在近期对话中、当前只用指代时，不能把模型偏好的最近订单当成顾客确认。
            recent_ids = set().union(*(mentioned_order_ids(item["content"]) for item in recent))
            ambiguous = (decision.about_specific_order and len(recent_ids) > 1
                         and not mentioned_order_ids(original)
                         and bool(re.search(r"(?:它|这单|那单|这笔|那笔|这个订单|那个订单)", original)))
            # 优先看顾客提到的对象，客服主动推荐的其他商品不应改变顾客的指代。
            user_turns = [item for item in recent if item.get("role") == "user"]
            ordered_models = mentioned_product_models_ordered([item["content"] for item in user_turns])
            if not ordered_models:
                ordered_models = mentioned_product_models_ordered([item["content"] for item in recent])
            user_names = {name for name in PRODUCTS if any(name in item["content"] for item in user_turns)}
            names = user_names or {name for name in PRODUCTS if any(name in item["content"] for item in recent)}
            choices = ordered_models if len(ordered_models) > 1 else names
            explicitly_named = bool(mentioned_product_models(original)) if ordered_models else any(
                name in original for name in names
            )
            singular_reference = bool(re.search(r"(?:它(?!们)|这个|那个|这款|那款)", original))
            plural_reference = bool(re.search(r"(?:它们|这两款|两者|两款|这几个|这些|分别)", original))
            ordinal = _ordinal_index(original)
            product_ambiguous = (not decision.about_specific_order and len(choices) > 1
                                 and not explicitly_named and singular_reference and not plural_reference
                                 and ordinal is None)
            product_models: list[str] = []
            product_reference: str | None = None
            query = original if rejected or ambiguous or product_ambiguous else decision.resolved_query
            if not rejected and not ambiguous and not explicitly_named:
                if plural_reference and len(ordered_models) > 1:
                    product_ambiguous = False
                    product_models = ordered_models
                    product_reference = "plural"
                    query = _expand_product_reference(original, ordered_models, None)
                elif ordinal is not None and 0 <= ordinal < len(ordered_models):
                    product_ambiguous = False
                    product_models = [ordered_models[ordinal]]
                    product_reference = "ordinal"
                    query = _expand_product_reference(original, ordered_models, ordinal)
                elif product_ambiguous:
                    product_models = ordered_models or sorted(names)
                    product_reference = "ambiguous"
            explicit_selection = explicit_selected_order_id(original)
            selected_order = (explicit_selection if is_order_selection(original)
                              and explicit_selection in known
                              and not rejected and not ambiguous else None)
            if selected_order:
                product_ambiguous = False
                resolved = (decision.resolved_query or "").strip()
                if resolved == original.strip() or str(selected_order) not in resolved:
                    prior_question = next(
                        (item["content"] for item in reversed(user_turns) if item["content"].strip()),
                        original,
                    )
                    query = f"订单 {selected_order}：{prior_question}"
            explicit_orders = mentioned_order_ids(original)
            multi_order_query = len(explicit_orders) > 1 and not is_order_selection(original)
            order_id = None if multi_order_query else selected_order or (
                decision.order_id if decision.about_specific_order and not rejected and not ambiguous else None
            )
            about_specific_order = False if multi_order_query else (
                decision.about_specific_order or bool(selected_order)
            )
            active_refund_order_id = state.get("active_refund_order_id")
            if (not active_refund_order_id and order_id is None
                    and (request_kind(query) in {"return_refund", "refund_only"}
                         or looks_like_refund_followup(original))):
                active_refund_order_id = refund_order_from_history(messages, state.get("customer_id"))
            return {
                "resolved_query": query, "order_id": order_id,
                "about_specific_order": about_specific_order,
                "active_refund_order_id": active_refund_order_id,
                "turn_resolution": {
                    "order_candidates": sorted(recent_ids),
                    "order_id": order_id,
                    "order_ambiguous": ambiguous,
                    "product_models": product_models,
                    "product_reference": product_reference,
                },
                "token_usage": usage or accumulate_token_usage(None, None),
                "trace": _merge_trace(
                    state, user_message=original, resolved_query=query,
                    coreference_status="resolved", coreference_error=None,
                    order_id_rejected=rejected, order_ambiguous=ambiguous,
                    product_ambiguous=product_ambiguous, product_models=product_models,
                    product_reference=product_reference,
                ),
            }
        except Exception as exc:
            active_refund_order_id = state.get("active_refund_order_id")
            if (not active_refund_order_id
                    and (request_kind(original) in {"return_refund", "refund_only"}
                         or looks_like_refund_followup(original))):
                active_refund_order_id = refund_order_from_history(messages, state.get("customer_id"))
            return {
                "resolved_query": original, "order_id": None, "about_specific_order": None,
                "active_refund_order_id": active_refund_order_id,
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
        recent_orders = recent_order_ids(state.get("messages") or [], self.recent_message_limit)
        recent_orders.update(
            order_id
            for item in recent if item.get("role") == "user"
            for order_id in mentioned_order_ids(item["content"])
        )
        unique_recent_order = next(iter(recent_orders)) if len(recent_orders) == 1 else None
        from ..tools.ticket_request import ticket_request_state, ticket_topic_switched
        requested = ticket_request_state(state.get("ticket_requested", False), state["user_message"])
        explicit_request = ticket_request_state(False, state["user_message"])
        catalog_query = False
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
            if requested and not explicit_request and ticket_topic_switched(state["user_message"], intent.value):
                requested = False
            if diagnostics.get("intent_scope_action") == "reject_scope":
                requested = False
            pure_small_talk = fixed_small_talk_reply(state["user_message"]) is not None
            if pure_small_talk and not explicit_request:
                requested = False
                intent = IntentLabel.SMALL_TALK
            followup_order = None
            ticket_order_candidate = None
            active_order = state.get("active_refund_order_id")
            current_orders = mentioned_order_ids(state["user_message"])
            if (requested and not state.get("order_id") and len(current_orders) == 1):
                candidate = next(iter(current_orders))
                if owns_demo_order(state["customer_id"], candidate):
                    ticket_order_candidate = candidate
            if (requested and not state.get("order_id") and not ticket_order_candidate
                    and unique_recent_order
                    and owns_demo_order(state["customer_id"], unique_recent_order)):
                ticket_order_candidate = unique_recent_order
            refund_continuation = (
                looks_like_refund_followup(state["user_message"])
                or request_kind(state["user_message"]) in {"return_refund", "refund_only"}
            )
            if (not active_order and refund_continuation and not state.get("order_id")
                    and state.get("about_specific_order") and not current_orders
                    and unique_recent_order
                    and owns_demo_order(state["customer_id"], unique_recent_order)):
                active_order = unique_recent_order
            if (not pure_small_talk and not requested and not state.get("order_id")
                    and not (state.get("trace") or {}).get("order_ambiguous")
                    and not (state.get("trace") or {}).get("product_ambiguous")
                    and state.get("about_specific_order") and active_order
                    and intent not in {IntentLabel.COMPLAINT, IntentLabel.HUMAN,
                                       IntentLabel.SMALL_TALK, IntentLabel.LOGISTICS}
                    and refund_continuation
                    and owns_demo_order(state["customer_id"], active_order)
                    and (not current_orders or current_orders == {active_order})):
                intent = IntentLabel.REFUND
                followup_order = active_order
            if requested:
                intent = IntentLabel.HUMAN
            route = route_for_intent(intent)
            if (state.get("trace") or {}).get("product_ambiguous"):
                route = ExitRoute.SCRIPT_REPLY
            elif intent == IntentLabel.PRODUCT and product_catalog_query(
                state.get("resolved_query") or state["user_message"]
            ):
                catalog_query = True
                route = ExitRoute.BUSINESS_DATA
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
                product_catalog=catalog_query,
                **diagnostics,
            ),
        }
        if followup_order:
            result.update(order_id=followup_order, about_specific_order=True)
            result["trace"].update(refund_followup_reused_order=followup_order)
        if ticket_order_candidate:
            result.update(order_id=ticket_order_candidate, about_specific_order=True)
            result["trace"]["ticket_order_from_message"] = ticket_order_candidate
        draft_order = (state.get("ticket_draft") or {}).get("order_id")
        if requested and not followup_order and not result.get("order_id") and draft_order:
            result.update(order_id=str(draft_order), about_specific_order=True)
            result["trace"]["ticket_draft_order"] = str(draft_order)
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
        if not order_id or not owns_demo_order(state["customer_id"], order_id):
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
            ToolContext(self.database, state["conversation_id"], self.knowledge,
                        customer_id=state["customer_id"]),
            self.tool_timeout_seconds, self.tool_max_retries,
        )
        self._emit({"kind": "tool_end", "id": call["id"], "name": "query_order",
                    "ok": outcome.ok, "attempts": outcome.attempts})
        if not outcome.ok:
            order_not_found = outcome.error_kind == "order_not_owned"
            return {
                "order_id": order_id,
                "order_data": None,
                "messages": [AIMessage(content="", tool_calls=[call]),
                             ToolMessage(content=outcome.as_tool_content(), tool_call_id=call["id"])],
                "stop_reason": "order_not_found" if order_not_found else "order_lookup_failed",
                "trace": _merge_trace(state, order_fetch="failed", order_id=order_id),
            }
        order_data = outcome.data
        selected_by_customer = mode == "selected" or (
            bool(order_id)
            and explicit_selected_order_id(state["user_message"]) == str(order_id)
        )
        if selected_by_customer and isinstance(order_data, dict):
            order_data = {**order_data, "selection_source": "customer_selected"}
        messages = [AIMessage(content="", tool_calls=[call]),
                    ToolMessage(content=outcome.as_tool_content(), tool_call_id=call["id"])]
        logistics_status = "skipped"
        discovery_errors = []
        # 付款状态不能判断是否已发货；已有运单时先查物流，避免询问已能查询的状态。
        needs_logistics = _needs_order_logistics(state.get("intent"), order_data)
        if needs_logistics and isinstance(order_data, dict) and order_data.get("tracking_no"):
            registry = await self.registry.refreshed()
            discovery_errors = [
                {"server": item.server, "error_type": item.error_type}
                for item in registry.discovery_errors
            ]
            spec = registry.get("query_logistics")
            tool_route = str(state.get("route") or ExitRoute.REFUND.value)
            if spec and "query_logistics" in registry.allowed_names(tool_route):
                logistics_call = {"name": "query_logistics", "args": {"tracking_no": order_data["tracking_no"]},
                                  "id": f"logistics_{uuid4().hex}"}
                self._emit({"kind": "tool_start", **logistics_call, "label": "查物流"})
                logistics = await execute_tool(
                    registry, logistics_call,
                    ToolContext(self.database, state["conversation_id"], self.knowledge,
                                customer_id=state["customer_id"]),
                    self.tool_timeout_seconds, self.tool_max_retries,
                )
                self._emit({"kind": "tool_end", "id": logistics_call["id"], "name": "query_logistics",
                            "ok": logistics.ok, "attempts": logistics.attempts})
                messages.extend([AIMessage(content="", tool_calls=[logistics_call]),
                                 ToolMessage(content=logistics.as_tool_content(), tool_call_id=logistics_call["id"])])
                logistics_status = "success" if logistics.ok else "failed"
                if logistics.ok and isinstance(logistics.data, dict):
                    order_data = {**order_data, "logistics": logistics.data}
                    if logistics.data.get("status") in {"已揽件", "运输中", "派送中"}:
                        order_data["delivery_record"] = "物流记录显示尚未签收"
                    elif logistics.data.get("status") == "已签收":
                        order_data["delivery_record"] = "物流记录显示已签收"
                else:
                    order_data = {
                        key: value for key, value in order_data.items()
                        if key not in {"logistics", "delivery_record"}
                    }
                    order_data["logistics_query"] = "failed"
            else:
                logistics_status = "unavailable"
                order_data = {
                    key: value for key, value in order_data.items()
                    if key not in {"logistics", "delivery_record"}
                }
                order_data["logistics_query"] = "unavailable"
        selection_bound = mode == "selected" or (
            bool(order_id) and not mentioned_order_ids(state["user_message"])
        )
        trace_updates: dict[str, Any] = {
            "order_fetch": mode,
            "order_id": order_id,
            "refund_logistics_fetch": logistics_status,
            "tool_discovery_errors": discovery_errors,
        }
        if selection_bound:
            trace_updates.update(order_ambiguous=False, product_ambiguous=False)
        update: dict[str, Any] = {
            "order_id": order_id, "order_data": order_data, "messages": messages,
            "trace": _merge_trace(state, **trace_updates),
        }
        if selection_bound:
            current_query = state.get("resolved_query") or state["user_message"]
            if not mentioned_order_ids(current_query):
                update["resolved_query"] = bind_order_to_query(
                    current_query,
                    str(order_id),
                    order_data if isinstance(order_data, dict) else None,
                )
            update["turn_resolution"] = {
                **(state.get("turn_resolution") or {}),
                "order_id": str(order_id),
                "order_source": "customer_selected" if mode == "selected" else "conversation",
            }
        if state.get("ticket_draft") is not None:
            update["ticket_draft"] = {
                **state["ticket_draft"],
                "order_id": str(order_id),
                "status": "collecting",
            }
        return update

    def route_after_order(self, state: ConversationState) -> str:
        return "fallback" if state.get("stop_reason") == "order_lookup_failed" else "retrieve_policy"

    async def fetch_logistics(self, state: ConversationState) -> dict[str, Any]:
        """物流问题在本轮先查询订单和物流，保留动态工具结果并隔离历史状态。"""
        if state.get("ticket_requested") and state.get("order_id"):
            return await self.fetch_order({**state, "about_specific_order": True})
        if state.get("intent") != IntentLabel.LOGISTICS.value:
            return {"trace": _merge_trace(state, order_fetch="skipped")}
        if state.get("order_id") and not state.get("about_specific_order"):
            state = {**state, "about_specific_order": True}
        return await self.fetch_order(state)

    def route_after_logistics(self, state: ConversationState) -> str:
        return "fallback" if state.get("stop_reason") == "order_lookup_failed" else "agent"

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
        search_queries = list(queries)
        if status == "expanded" and state.get("intent") == IntentLabel.REFUND.value and state.get("about_specific_order"):
            # 办理路径和适用条件是两类不同依据，各自检索后再合并。
            search_queries.extend([
                "如何申请退款及已发货订单拒收退款流程",
                "退货退款适用范围与签收起算条件",
            ])
        if state.get("intent") in {
            IntentLabel.AFTER_SALES.value,
            IntentLabel.REFUND.value,
        }:
            after_sales_queries: list[str] = []
            if re.search(r"(?:维修|保修|故障|寄修)", query):
                after_sales_queries.extend([
                    "电子商品保修 12 个月 维修政策 寄修流程",
                    "电子商品故障 维修 保修 适用条件",
                ])
            if re.search(r"(?:少件|缺件|少发|漏发|少配件|配件|缺配件)", query):
                after_sales_queries.extend([
                    "少发漏发 换货条件 配件齐全 换货运费",
                    "商品少配件 售后处理 配件齐全",
                ])
            search_queries.extend(dict.fromkeys(after_sales_queries))
        refusal_query = None
        order_data = state.get("order_data")
        if (state.get("intent") == IntentLabel.REFUND.value
                and state.get("about_specific_order")
                and isinstance(order_data, Mapping)
                and order_data.get("status") == "已发货"):
            refusal_query = "已发货订单拒收退款流程"
        result = await self._retrieve(
            state, queries=search_queries, refusal_query=refusal_query
        )
        result.update(expanded_queries=queries, token_usage=usage or accumulate_token_usage(None, None))
        result["trace"].update(expanded_queries=queries, expansion_status=status, expansion_error=error)
        return result

    async def force_knowledge_retrieval(self, state: ConversationState) -> dict[str, Any]:
        return await self._retrieve(state)

    async def _retrieve(
        self, state: ConversationState, *, queries: list[str] | None = None,
        refusal_query: str | None = None,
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
            if refusal_query is not None:
                supplementary = await asyncio.wait_for(
                    asyncio.to_thread(self.knowledge.search_with_diagnostics, refusal_query),
                    timeout=self.retrieval_timeout_seconds,
                )
                known_ids = {item.get("id") for item in candidates}
                for item in supplementary["results"]:
                    item = dict(item)
                    if item.get("id") not in known_ids:
                        candidates.append(item)
                        known_ids.add(item.get("id"))
                diagnostics["refusal_supplemental"] = {
                    "query": refusal_query,
                    "candidate_ids": [item.get("id") for item in supplementary["results"]],
                }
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
            "refusal_supplemental": diagnostics.get("refusal_supplemental"),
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
        score_gate = decision
        entry_point = "retrieval_low_conf"
        confidence_trace = {}
        selfcheck_trace = {"outcome": "not_run"}
        selfcheck_error = False
        partial_missing = []
        usage = state.get("token_usage") or accumulate_token_usage(None, None)
        threshold = getattr(self.settings, "evidence_confidence_threshold", None)
        if strategy == "hybrid_rerank" and threshold is not None and not diagnostics.get("error") and not diagnostics.get("out_of_scope"):
            from ..flywheel.confidence import compute_evidence_confidence
            candidates = list(state.get("retrieval_candidates") or [])
            confidence = compute_evidence_confidence(candidates, getattr(self.knowledge, "rerank_min_score", .05))
            confidence_trace = {"score": confidence.score, "threshold": threshold, **confidence.signals}
            passed = bool(candidates) and confidence.score >= threshold
            decision = EvidenceGateDecision(passed, json.dumps(confidence_trace, ensure_ascii=False), None if passed else "knowledge_weak_evidence", tuple({**item, "eligible": True} for item in candidates if float(item.get("score", 0)) >= max(.02, confidence.signals["top1_score"]*.1)) if passed else (), "ch09 calibrated confidence")
        # 组合分未过线但单条证据达到检索下限时，只允许自评确认的部分回答。
        partial_probe = (not decision.passed and score_gate.passed
                         and decision.stop_reason == "knowledge_weak_evidence"
                         and getattr(self.settings, "evidence_selfcheck", False))
        check_candidates = score_gate.candidates if partial_probe else decision.candidates
        refund_case = None
        refund_cases = {key: dict(value) for key, value in (state.get("refund_cases") or {}).items()}
        if (state.get("route") == ExitRoute.REFUND.value and state.get("order_id")
                and getattr(self.settings, "evidence_selfcheck", False)):
            order_id = str(state["order_id"])
            refund_case = build_refund_case(
                order_id=order_id,
                order_data=state.get("order_data"),
                messages=list(state.get("messages") or []),
                sources=list(check_candidates) if (decision.passed or partial_probe) else [],
                question=state.get("resolved_query") or state["user_message"],
                previous=refund_cases.get(order_id),
                customer_id=state.get("customer_id"),
            )
        if (decision.passed or partial_probe) and getattr(self.settings, "evidence_selfcheck", False):
            from ..flywheel.selfcheck import check_sufficient, review_refund_claims, verified_refund_eligibility
            try:
                refund_inputs = (
                    {
                        "order_data": state.get("order_data"),
                        "recent_dialogue": self._context_dialogue(state),
                        "refund_case": model_refund_case(refund_case),
                    }
                    if state.get("route") == ExitRoute.REFUND.value
                    else {}
                )
                sufficient = await asyncio.wait_for(check_sufficient(
                    self.model,
                    state.get("resolved_query") or state["user_message"],
                    list(check_candidates),
                    self.structured_output_method,
                    **refund_inputs,
                ), timeout=self.retrieval_timeout_seconds)
                if sufficient.outcome == "partial":
                    ids = set(sufficient.source_ids)
                    valid = {item.get("id") for item in check_candidates}
                    if not ids or not ids <= valid or not sufficient.missing:
                        raise ValueError("部分回答的证据或待补信息无效")
                    partial_missing = sufficient.missing
                    entry_point = "self_check"
                    decision = EvidenceGateDecision(True, sufficient.reason, None,
                        tuple(item for item in check_candidates if item.get("id") in ids), decision.criterion)
                if refund_case is not None and decision.passed:
                    refund_case = build_refund_case(
                        order_id=str(state["order_id"]),
                        order_data=state.get("order_data"),
                        messages=list(state.get("messages") or []),
                        sources=list(decision.candidates),
                        question=state.get("resolved_query") or state["user_message"],
                        previous=refund_case,
                        customer_id=state.get("customer_id"),
                    )
                eligibility_confirmed = (verified_refund_eligibility(sufficient, list(decision.candidates))
                                         if state.get("route") == ExitRoute.REFUND.value else False)
                if partial_probe:
                    eligibility_confirmed = False
                eligibility_review = None
                if eligibility_confirmed:
                    try:
                        eligibility_sources = [item for item in decision.candidates
                                               if item.get("id") == sufficient.eligibility_source_id]
                        checked, review_raw = await asyncio.wait_for(review_refund_claims(
                            self.model, self.structured_output_method, "本笔订单符合退款资格。",
                            state.get("resolved_query") or state["user_message"],
                            state.get("order_data"), eligibility_sources, self._context_dialogue(state),
                            refund_case=model_refund_case(refund_case),
                        ), timeout=self.retrieval_timeout_seconds)
                        usage = accumulate_token_usage(usage, review_raw)
                        eligibility_review = [item.model_dump() for item in checked.unsupported]
                        eligibility_confirmed = not eligibility_review
                    except Exception as exc:
                        eligibility_confirmed = False
                        eligibility_review = {"error_type": type(exc).__name__}
                if refund_case is not None:
                    refund_case = finalize_refund_case(
                        refund_case,
                        model_eligibility_confirmed=eligibility_confirmed,
                        order_confirmation_required=sufficient.order_confirmation_required,
                    )
                    refund_cases[str(state["order_id"])] = refund_case
                selfcheck_trace = {"outcome": sufficient.outcome, "reason": sufficient.reason,
                                   "partial_probe": partial_probe,
                                   "missing": sufficient.missing,
                                   "source_ids": sufficient.source_ids,
                                   "order_confirmation_required": sufficient.order_confirmation_required,
                                   "refund_eligibility_confirmed": eligibility_confirmed,
                                   "eligibility_source_id": sufficient.eligibility_source_id,
                                   "eligibility_quote": sufficient.eligibility_quote,
                                   "eligibility_review": eligibility_review,
                                   "refund_case": model_refund_case(refund_case)}
            except Exception as exc:
                selfcheck_error = True
                selfcheck_trace = {"outcome": "error", "error_type": type(exc).__name__}
                decision = EvidenceGateDecision(False, "证据充分性检查暂时不可用", "knowledge_self_check_error", (), decision.criterion)
                if refund_case is not None:
                    refund_case = finalize_refund_case(
                        refund_case,
                        model_eligibility_confirmed=False,
                        order_confirmation_required=False,
                    )
                    refund_cases[str(state["order_id"])] = refund_case
                    selfcheck_trace["refund_case"] = model_refund_case(refund_case)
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
            "refund_case": model_refund_case(refund_case),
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
            if refund_case is not None and not (refund_case.get("decision") or {}).get("model_eligibility_confirmed"):
                refund_case = finalize_refund_case(
                    refund_case,
                    model_eligibility_confirmed=False,
                    order_confirmation_required=False,
                )
                refund_cases[str(state["order_id"])] = refund_case
                trace["evidence_gate"]["refund_case"] = model_refund_case(refund_case)
            return {
                "evidence": [],
                "evidence_context": "",
                "evidence_strength": "weak",
                "sources": [],
                "stop_reason": decision.stop_reason,
                "token_usage": usage,
                "refund_case": refund_case,
                "refund_cases": refund_cases,
                "active_refund_order_id": (state.get("order_id") if refund_case is not None
                                            else state.get("active_refund_order_id")),
                "trace": trace,
            }

        self._emit({"kind": "sources", "sources": sources})
        return {
            "evidence": sources,
            "evidence_context": build_evidence_context(sources),
            "evidence_strength": "strong",
            "sources": sources,
            "stop_reason": None,
            "token_usage": usage,
            "refund_case": refund_case,
            "refund_cases": refund_cases,
            "active_refund_order_id": state.get("order_id") if refund_case is not None else state.get("active_refund_order_id"),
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

        fixed = fixed_small_talk_reply(state["user_message"])
        if fixed is not None:
            text, reason = fixed
        elif (state.get("trace") or {}).get("product_ambiguous"):
            models = "、".join((state.get("trace") or {}).get("product_models") or [])
            text, reason = f"前面提到了 {models}。你想问哪一个？", "product_ambiguous"
        elif state.get("intent") != IntentLabel.OTHER.value:
            text, reason = SMALL_TALK_REPLY, "small_talk_fixed_reply"
        elif (state.get("trace") or {}).get("intent_scope_action") == "reject_scope":
            text, reason = SCOPE_FALLBACK, "out_of_scope_fixed_reply"
        else:
            text, reason = OTHER_REPLY, "other_fixed_reply"
        return self._fixed_response(state, text, reason, [], clear_evidence=True)

    def fallback_reply(self, state: ConversationState) -> dict[str, Any]:
        """弱证据或 Agent 失败时统一兜底，正文不带任何引用。"""

        stop_reason = state.get("stop_reason") or "fallback"
        known_models = sorted(_known_product_models(state))
        knowledge_fallback = (
            f"你提到的 {'、'.join(known_models)}，当前资料没有足够依据回答这个问题。"
            "你可以说明具体想确认的功能或情况，或稍后重试；需要跟进时也可以明确告诉我建工单。"
            if known_models else EVIDENCE_FALLBACK
        )
        text = (
            SCOPE_FALLBACK
            if stop_reason == "knowledge_out_of_scope"
            else "物流查询服务暂时不可用，请稍后重试；如果需要跟进，可以明确告诉我建工单。"
            if stop_reason == "tool_discovery_failed"
            else "知识查询暂时不可用，请稍后重试；如果需要跟进，可以明确告诉我建工单。"
            if stop_reason in {"knowledge_retrieval_failed", "knowledge_gate_error"}
            else "暂时无法查询这笔订单，请稍后重试；如果需要跟进，可以明确告诉我建工单。"
            if stop_reason == "order_lookup_failed"
            else "没有找到这笔订单，请核对订单号后重试。"
            if stop_reason == "order_not_found"
            else "证据检查暂时不可用，请稍后重试。"
            if stop_reason == "knowledge_self_check_error"
            else REFUND_EVIDENCE_FALLBACK
            if state.get("route") == ExitRoute.REFUND.value
            else knowledge_fallback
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
            refund_case=model_refund_case(state.get("refund_case")),
            refund_cases={
                key: model_refund_case(value)
                for key, value in (state.get("refund_cases") or {}).items()
            },
            tool_discovery_errors=previous.get("tool_discovery_errors") or [],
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
            "refund_case": trace.get("refund_case"),
            "tool_discovery_errors": trace.get("tool_discovery_errors") or [],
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
