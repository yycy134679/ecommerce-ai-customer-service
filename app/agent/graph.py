from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .state import ConversationState, reset_turn_fields


def prepare_turn(_state: ConversationState) -> dict:
    return reset_turn_fields()


def build_conversation_graph(
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    """构建本卡的最小图；业务节点在后续任务卡接入。"""

    builder = StateGraph(ConversationState)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", END)
    return builder.compile(checkpointer=checkpointer)
