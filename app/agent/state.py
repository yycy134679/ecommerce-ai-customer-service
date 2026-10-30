from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class TokenUsage(TypedDict):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class ConversationState(TypedDict):
    """一张图跨轮保存的会话状态；轮次字段由每轮开始节点重置。"""

    retrieval_performed: bool
    turn_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    conversation_id: str
    summary: str | None
    summary_upto_msg_id: int | None
    layer1_from_msg_id: int | None
    customer_id: str
    user_message: str
    resolved_query: str
    tool_catalog: dict[str, dict[str, Any]]
    ticket_requested: bool
    ticket_draft: dict[str, Any] | None
    turn_resolution: dict[str, Any] | None
    intent_confidence: float | None
    about_specific_order: bool | None
    order_id: str | None
    order_data: dict[str, Any] | None
    refund_case: dict[str, Any] | None
    refund_cases: dict[str, dict[str, Any]]
    active_refund_order_id: str | None
    expanded_queries: list[str]
    interrupt: dict[str, Any] | None
    intent: str | None
    route: str | None
    retrieval_candidates: list[dict[str, Any]]
    retrieval_diagnostics: dict[str, Any]
    evidence: list[dict[str, Any]]
    evidence_context: str
    evidence_strength: str | None
    sources: list[dict[str, Any]]
    final_answer: str
    turn_status: str
    agent_steps: int
    token_usage: TokenUsage
    action_suggestions: list[dict[str, Any]]
    stop_reason: str | None
    trace: dict[str, Any]


def reset_turn_fields() -> dict[str, Any]:
    """为新一轮清空只属于上一轮的状态，不触碰跨轮消息和身份。"""

    return {
        "retrieval_performed": False,
        "tool_catalog": {},
        "turn_resolution": None,
        "resolved_query": "",
        "intent_confidence": None,
        "about_specific_order": None,
        "order_id": None,
        "order_data": None,
        "refund_case": None,
        "expanded_queries": [],
        "interrupt": None,
        "intent": None,
        "route": None,
        "retrieval_candidates": [],
        "retrieval_diagnostics": {},
        "evidence": [],
        "evidence_context": "",
        "evidence_strength": None,
        "sources": [],
        "final_answer": "",
        "turn_status": "pending",
        "agent_steps": 0,
        "token_usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        },
        "action_suggestions": [],
        "stop_reason": None,
        "trace": {},
    }
