from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .react import AGENT_FALLBACK, AGENT_FINAL, AGENT_TOOLS, ReActNodes
from .state import ConversationState, reset_turn_fields
from .workflow import ExitRoute, WorkflowNodes


def prepare_turn(_state: ConversationState) -> dict:
    return reset_turn_fields()


def build_conversation_graph(
    checkpointer: BaseCheckpointSaver,
    *,
    workflow: WorkflowNodes,
    react: ReActNodes,
) -> CompiledStateGraph:
    """编译唯一的生产业务图；流式与非流式入口共用这一实例。"""

    builder = StateGraph(ConversationState)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_node("coreference", workflow.resolve_coreference)
    builder.add_node("classify_intent", workflow.classify_intent)
    builder.add_node("knowledge_retrieval", workflow.force_knowledge_retrieval)
    builder.add_node("fetch_logistics", workflow.fetch_logistics)
    builder.add_node("fetch_order", workflow.fetch_order)
    builder.add_node("retrieve_policy", workflow.retrieve_policy)
    builder.add_node("evidence_gate", workflow.knowledge_evidence_gate)
    builder.add_node("agent", react.agent_llm)
    builder.add_node("agent_tools", react.agent_tools)
    builder.add_node("complaint", workflow.complaint_reply)
    builder.add_node("script_reply", workflow.script_reply)
    builder.add_node("fallback", workflow.fallback_reply)
    builder.add_node("trace", workflow.trace_turn)
    builder.add_node("audit", workflow.audit_turn)

    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", "coreference")
    builder.add_edge("coreference", "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        workflow.route_after_intent,
        {
            ExitRoute.KNOWLEDGE.value: "knowledge_retrieval",
            ExitRoute.BUSINESS_DATA.value: "fetch_logistics",
            ExitRoute.COMPLAINT.value: "complaint",
            ExitRoute.REFUND.value: "fetch_order",
            ExitRoute.SCRIPT_REPLY.value: "script_reply",
        },
    )
    builder.add_edge("knowledge_retrieval", "evidence_gate")
    builder.add_conditional_edges(
        "fetch_logistics",
        workflow.route_after_logistics,
        {"agent": "agent", "fallback": "fallback"},
    )
    builder.add_conditional_edges(
        "fetch_order",
        workflow.route_after_order,
        {"retrieve_policy": "retrieve_policy", "fallback": "fallback"},
    )
    builder.add_edge("retrieve_policy", "evidence_gate")
    builder.add_conditional_edges(
        "evidence_gate",
        workflow.route_after_evidence,
        {"agent": "agent", "fallback": "fallback"},
    )
    builder.add_conditional_edges(
        "agent",
        react.route_after_agent_llm,
        {
            AGENT_TOOLS: "agent_tools",
            AGENT_FINAL: "trace",
            AGENT_FALLBACK: "fallback",
        },
    )
    builder.add_edge("agent_tools", "agent")
    builder.add_edge("complaint", "trace")
    builder.add_edge("script_reply", "trace")
    builder.add_edge("fallback", "trace")
    builder.add_edge("trace", "audit")
    builder.add_edge("audit", END)
    return builder.compile(checkpointer=checkpointer)
