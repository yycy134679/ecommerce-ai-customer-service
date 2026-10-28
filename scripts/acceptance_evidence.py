"""复测退款准备和选错订单换码；业务写入独立 SQLite，知识库只读。"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
from langchain_core.messages import SystemMessage

from app.agent.react import ReActNodes
from app.config import load_settings
from app.db.base import Base
from app.db.database import Database
from app.factory import create_app
from app.model import build_chat_model
from scripts.acceptance_ch08 import parse_sse


async def compare_tool_choice(app, state):
    """固定首次决策输入，仅改变思考强度；不执行模型选择的工具。"""
    registry = await app.state.tool_registry.refreshed()
    first_agent_message = next((index for index, message in enumerate(state["messages"])
                                if message.type == "ai" and not any(
                                    call["name"] == "query_order" for call in message.tool_calls)),
                               len(state["messages"]))
    first_state = {**state, "messages": state["messages"][:first_agent_message],
                   "agent_steps": 0, "action_suggestions": []}
    tools = [registry.get(name).tool for name in registry.allowed_names(state["route"])]
    nodes = ReActNodes(model=app.state.chat_model, registry=registry, database=app.state.database,
                       knowledge=app.state.knowledge, settings=app.state.settings)
    messages = [SystemMessage(content=nodes._system_prompt(first_state)),
                *nodes._model_messages(first_state)]
    results = []
    for repetition in range(2):
        for effort in ("none", "medium"):
            model = build_chat_model(app.state.settings.model_copy(update={"llm_reasoning_effort": effort}))
            response = await model.bind_tools(tools).ainvoke(messages)
            results.append({"repetition": repetition + 1, "effort": effort,
                            "text": response.content, "tool_calls": response.tool_calls,
                            "usage": response.usage_metadata,
                            "unknown_tools": [call["name"] for call in response.tool_calls
                                              if call["name"] not in {tool.name for tool in tools}]})
    return {"available_tools": [tool.name for tool in tools], "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="已获这两条链路的真实模型调用授权")
    parser.add_argument("--compare-tool-choice", action="store_true", help="另做相同输入的 none/medium 首次工具选择对比，不执行工具")
    args = parser.parse_args()
    if not args.live:
        parser.error("真实模型复测需要授权并传入 --live")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    root = Path("data/ch09/acceptance") / f"evidence-issue35-{stamp}-{uuid4().hex[:6]}"
    root.mkdir(parents=True, exist_ok=False)
    original = load_settings()
    settings = original.model_copy(update={
        "database_url": f"sqlite:///{root.resolve()}/business.sqlite",
        "checkpoint_path": root / "checkpoints.sqlite",
        "evidence_selfcheck": True,
    })
    app = create_app(settings)
    Base.metadata.create_all(app.state.database.engine)
    knowledge_database = Database(original.database_url)
    app.state.knowledge._database = knowledge_database
    try:
        with TestClient(app) as client:
            for name, question, order_id in [
                ("refund", "我想申请退款，需要准备哪些信息？", "207373"),
                ("exchange", "我买的卫衣小了，想换大一码，需要怎么操作？", "207372"),
            ]:
                session_id = f"evidence-{name}-{uuid4().hex[:12]}"
                response = client.post("/chat/stream", json={"session_id": session_id, "message": question})
                response.raise_for_status()
                initial = parse_sse(response.text)
                paused = next((item["data"] for item in initial if item["event"] == "interrupt"), None)
                events, chosen = initial, None
                if paused and paused.get("kind") == "select_order":
                    chosen = next(item for item in paused["orders"] if item["order_id"] == order_id)
                    response = client.post("/api/actions/resume", json={"session_id": session_id, "order_id": order_id})
                    response.raise_for_status()
                    events = parse_sse(response.text)
                state = client.portal.call(app.state.agent_runtime.graph.aget_state,
                                           {"configurable": {"thread_id": session_id}}).values
                report = {
                    "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    "question": question, "session_id": session_id, "selected_order": chosen,
                    "models": {"agent": settings.llm_model, "intent_backend": settings.intent_backend,
                               "reasoning_effort": settings.llm_reasoning_effort},
                    "initial_events": initial, "resume_events": events,
                    "retrieval_candidates": state.get("retrieval_candidates"),
                    "sources": state.get("sources"), "trace": state.get("trace"),
                    "answer": state.get("final_answer"), "actions": state.get("action_suggestions"),
                }
                (root / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({"scenario": name, "report": str(root / f"{name}.json"),
                                  "selected_order": chosen, "answer": report["answer"],
                                  "actions": report["actions"],
                                  "self_check": (report["trace"].get("evidence_gate") or {}).get("self_check"),
                                  "tools": report["trace"].get("agent_tools")}, ensure_ascii=False), flush=True)
                if args.compare_tool_choice:
                    comparison = client.portal.call(compare_tool_choice, app, state)
                    (root / f"{name}-tool-comparison.json").write_text(
                        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(json.dumps({"scenario": name, "comparison": comparison}, ensure_ascii=False), flush=True)
                assert chosen, f"{name} 未出现预期订单选择"
                assert any(item["event"] == "done" for item in events), f"{name} 未完成"
    finally:
        knowledge_database.engine.dispose()
        app.state.database.engine.dispose()


if __name__ == "__main__":
    main()
