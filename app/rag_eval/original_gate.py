"""D 桶的隔离知识出口图：复用生产检索、证据闸、Agent 和兜底节点。

这里不调用独立评估生成器。每次 D 桶题走：
``force_knowledge_retrieval`` → ``knowledge_evidence_gate`` → ``agent_llm`` /
``agent_tools`` → ``fallback_reply``。节点、组合阈值、自检、异常和部分回答都来自
生产 ``app.agent``；只把知识库、会话数据库和工具调用限制在评估隔离环境。
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from ..agent.react import AGENT_FALLBACK, AGENT_FINAL, AGENT_TOOLS, ReActNodes
from ..agent.state import ConversationState
from ..agent.workflow import ExitRoute, WorkflowNodes
from ..knowledge.retrieval import KnowledgeBase
from ..tools.registry import build_registry
from .execution import EvaluationStopped


def build_knowledge_gate(engine, registry=None):
    """编译只含知识出口节点的隔离图，生产行为保持不变。"""
    settings = engine.settings
    knowledge = KnowledgeBase(
        database=engine.database,
        store=engine.store,
        embeddings=engine.embeddings,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
        strategy=settings.retrieval_strategy,
        reranker=engine.reranker,
        understanding=engine.understanding,
        guard=engine.guard,
        rerank_min_score=settings.rerank_min_score,
        rerank_top_k=settings.rerank_top_k,
    )
    workflow = WorkflowNodes(
        model=engine.model, knowledge=knowledge, registry=registry,
        database=engine.database, settings=settings,
        structured_output_method=settings.structured_output_method,
        retrieval_timeout_seconds=settings.retrieval_timeout_seconds,
    )
    react = ReActNodes(
        model=engine.model,
        registry=registry or build_registry(engine.database, settings),
        database=engine.database, knowledge=knowledge, settings=settings,
    )
    builder = StateGraph(ConversationState)
    builder.add_node("knowledge_retrieval", workflow.force_knowledge_retrieval)
    builder.add_node("evidence_gate", workflow.knowledge_evidence_gate)
    builder.add_node("agent", react.agent_llm)
    builder.add_node("agent_tools", react.agent_tools)
    builder.add_node("fallback", workflow.fallback_reply)
    builder.add_edge(START, "knowledge_retrieval")
    builder.add_edge("knowledge_retrieval", "evidence_gate")
    builder.add_conditional_edges(
        "evidence_gate", workflow.route_after_evidence,
        {"agent": "agent", "fallback": "fallback"},
    )
    builder.add_conditional_edges(
        "agent", react.route_after_agent_llm,
        {AGENT_TOOLS: "agent_tools", AGENT_FINAL: END, AGENT_FALLBACK: "fallback"},
    )
    builder.add_edge("agent_tools", "agent")
    builder.add_edge("fallback", END)
    return builder.compile()


def state_for_case(case: dict, run_id: str, attempt: int = 0) -> ConversationState:
    """只给知识出口需要的状态；不进入指代、意图、审计和业务工具。"""
    query = case["query"]
    return {
        "retrieval_performed": False,
        "turn_id": uuid4().hex,
        "messages": [HumanMessage(content=query)],
        "conversation_id": f"rag-eval-original:{run_id}:{case['id']}:{attempt}",
        "summary": None,
        "summary_upto_msg_id": None,
        "layer1_from_msg_id": None,
        "customer_id": "evaluation",
        "user_message": query,
        "resolved_query": query,
        "tool_catalog": {},
        "ticket_requested": False,
        "intent_confidence": 1.0,
        "about_specific_order": False,
        "order_id": None,
        "order_data": None,
        "expanded_queries": [],
        "interrupt": None,
        "intent": "商品咨询",
        "route": ExitRoute.KNOWLEDGE.value,
        "retrieval_candidates": [],
        "retrieval_diagnostics": {},
        "evidence": [],
        "evidence_context": "",
        "evidence_strength": None,
        "sources": [],
        "final_answer": "",
        "turn_status": "pending",
        "agent_steps": 0,
        "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "action_suggestions": [],
        "stop_reason": None,
        "trace": {},
    }


def _compact_candidates(candidates: list[dict]) -> list[dict]:
    return [
        {key: item.get(key) for key in (
            "rank", "id", "score", "eligible", "section_path", "question",
            "answer", "category", "content_type", "is_key_clause",
        )}
        for item in candidates
    ]


def _merge_previous_usage(row: dict, existing: dict | None) -> None:
    """续跑重试失败题时保留上一次已发生的调用，不覆盖原始用量。"""
    previous = ((existing or {}).get("usage") or {}).get("calls") or []
    current = (row.get("usage") or {}).get("calls") or []
    if previous:
        row["usage"] = {"calls": [*previous, *current]}


def classify_result(case: dict, final: dict | None) -> dict:
    """把知识出口图的最终状态转成可续跑的 D 桶结果。"""
    base = {"id": case["id"], "bucket": case["bucket"], "query": case["query"],
            "strategy": "online_refusal", "mode": "production_knowledge_exit_graph"}
    if not final:
        return {**base, "status": "failed", "stage": "graph", "error": "知识出口图没有返回状态"}
    trace = final.get("trace") or {}
    gate = dict(trace.get("evidence_gate") or {})
    retrieval = dict(trace.get("retrieval") or {})
    selfcheck = dict(gate.get("self_check") or {})
    base.update(
        gate=gate,
        retrieval=retrieval,
        candidates=_compact_candidates(list(final.get("retrieval_candidates") or [])),
        diagnostics=dict(final.get("retrieval_diagnostics") or {}),
        sources=[
            {key: item.get(key) for key in ("citation", "id", "section_path", "question", "answer")}
            for item in (final.get("sources") or [])
        ],
        final_answer=final.get("final_answer") or "",
        stop_reason=final.get("stop_reason"),
    )
    tokens = dict(final.get("token_usage") or {})
    captured = any(
        float(tokens.get(key) or 0) > 0
        for key in ("input_tokens", "output_tokens", "total_tokens")
    )
    token_status = "partial" if captured else "unknown"
    base["usage"] = {"calls": [{
        "stage": "production_gate_graph",
        "input_tokens": tokens.get("input_tokens") if captured else None,
        "output_tokens": tokens.get("output_tokens") if captured else None,
        "total_tokens": tokens.get("total_tokens") if captured else None,
        "tokens_status": token_status,
        "cost": None, "currency": None, "cost_status": "unknown",
    }]}
    if retrieval.get("error"):
        return {**base, "status": "failed", "stage": "retrieval",
                "error": f"知识检索失败：{retrieval['error']}"}
    if selfcheck.get("outcome") == "error":
        return {**base, "status": "failed", "stage": "gate",
                "error": f"证据自检失败：{selfcheck.get('error_type', 'unknown')}"}
    if not gate:
        return {**base, "status": "failed", "stage": "gate", "error": "证据闸没有返回结果"}
    if not gate.get("passed"):
        return {**base, "status": "completed", "refused": True,
                "reason": gate.get("reason") or final.get("stop_reason")}
    if final.get("turn_status") == "failed":
        return {**base, "status": "failed", "stage": "generation",
                "error": f"生成失败：{final.get('stop_reason') or 'agent_failed'}"}
    if final.get("stop_reason") != "agent_answered" or not final.get("final_answer"):
        return {**base, "status": "failed", "stage": "generation",
                "error": f"生成未收敛：{final.get('stop_reason') or 'unknown'}"}
    return {**base, "status": "completed", "refused": False,
            "reason": "证据闸放行并生成回答"}


async def evaluate_refusal_case(
    case: dict,
    *,
    run_id: str,
    gate_graph,
    timeout: float = 180.0,
    retry_delay: float = 2.0,
    semaphore: asyncio.Semaphore | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    existing: dict | None = None,
    save: Callable[[dict], None] | None = None,
) -> dict:
    """跑一次隔离知识出口图；失败保留阶段和原始候选，续跑整题重试。"""
    semaphore = semaphore or asyncio.Semaphore(1)
    if existing and existing.get("status") == "completed":
        return existing
    started_at = time.monotonic()
    previous_duration = float(existing.get("duration_seconds") or 0) if existing else 0.0
    last_error = "graph:unknown"
    for attempt in range(2):
        if cancelled():
            raise EvaluationStopped()
        try:
            async with semaphore:
                if cancelled():
                    raise EvaluationStopped()
                final = await asyncio.wait_for(
                    gate_graph.ainvoke(state_for_case(case, run_id, attempt)), timeout
                )
            row = classify_result(case, final)
            _merge_previous_usage(row, existing)
            row["duration_seconds"] = round(previous_duration + (time.monotonic() - started_at), 3)
            if save is not None:
                save(row)
            return row
        except EvaluationStopped:
            raise
        except Exception as exc:
            last_error = f"graph:{type(exc).__name__}"
            if attempt == 0:
                if retry_delay:
                    await asyncio.sleep(retry_delay)
                if cancelled():
                    raise EvaluationStopped()
    row = {"id": case["id"], "bucket": case["bucket"], "query": case["query"],
           "strategy": "online_refusal", "mode": "production_knowledge_exit_graph",
           "status": "failed", "stage": "graph", "error": last_error,
           "duration_seconds": round(previous_duration + (time.monotonic() - started_at), 3)}
    previous_calls = ((existing or {}).get("usage") or {}).get("calls") or []
    row["usage"] = {"calls": [*previous_calls, {
        "stage": "production_gate_graph", "input_tokens": None, "output_tokens": None,
        "total_tokens": None, "cost": None, "currency": None, "cost_status": "unknown",
        "elapsed_seconds": row["duration_seconds"],
    }]}
    if save is not None:
        save(row)
    return row
