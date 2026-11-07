from __future__ import annotations

import argparse
import json
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.config import Settings
from app.db.base import Base
from app.db.models import LowConfidenceQuestion, Ticket
from app.factory import create_app


def _strong_report() -> dict[str, Any]:
    return {
        "results": [
            {
                "id": 11,
                "score": 0.91,
                "eligible": True,
                "question": "退款多久到账？",
                "answer": "退款在 1 到 3 个工作日到账。",
                "category": "退款",
                "section_path": "售后政策 > 退款",
            }
        ],
        "diagnostics": {
            "best_score": 0.91,
            "batch_min_score": 0.05,
            "batch_eligible": True,
            "candidate_min_score": 0.091,
        },
    }


def _weak_report() -> dict[str, Any]:
    return {
        "results": [
            {
                "id": 12,
                "score": 0.01,
                "eligible": False,
                "question": "火星殖民地退款多久到账？",
                "answer": "这条弱相关示例不应被采用。",
                "category": "退款",
                "section_path": "售后政策 > 退款",
            }
        ],
        "diagnostics": {
            "best_score": 0.01,
            "batch_min_score": 0.05,
            "batch_eligible": False,
            "candidate_min_score": 0.02,
        },
    }


class _ScriptedKnowledge:
    """离线验收固定返回两份检索报告，只替换知识上游，不绕过图节点。"""

    strategy = "hybrid_rerank"
    score_type = "Rerank"

    def __init__(self, reports: Sequence[dict[str, Any]]) -> None:
        self._reports = list(reports)
        self.queries: list[str] = []

    def search_multi_with_diagnostics(self, keyword, queries):
        return self.search_with_diagnostics(keyword)

    def search_with_diagnostics(
        self, keyword: str, category: str | None = None
    ) -> dict[str, Any]:
        self.queries.append(keyword)
        if not self._reports:
            raise AssertionError("离线验收的检索报告已用尽")
        return self._reports.pop(0)


@dataclass(frozen=True)
class ScenarioOutcome:
    key: str
    title: str
    message: str
    intent: str | None
    route: str | None
    forced_rag: bool
    gate_passed: bool | None
    gate_reason: str | None
    agent_steps: int
    tools: tuple[str, ...]
    actions: tuple[str, ...]
    stop_reason: str | None
    sources: int
    low_confidence: bool
    tickets: int
    agent_model_called: bool
    final_answer: str
    events: tuple[str, ...]
    evidence: tuple[str, ...]
    passed: bool
    failures: tuple[str, ...]


@dataclass(frozen=True)
class AcceptanceReport:
    mode: str
    scenarios: tuple[ScenarioOutcome, ...]

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.scenarios)

    @property
    def passed_count(self) -> int:
        return sum(item.passed for item in self.scenarios)

    def as_dict(self) -> dict[str, Any]:
        caveat = (
            "离线确定性假模型、固定知识报告和临时 SQLite，不代表真实模型、Milvus 或 MySQL 验收"
            if self.mode == "offline"
            else "真实聊天模型、真实 Milvus 检索和真实 MySQL 审计；不含服务重启续接"
        )
        return {
            "mode": self.mode,
            "passed": self.passed,
            "passed_count": self.passed_count,
            "total": len(self.scenarios),
            "caveat": caveat,
            "scenarios": [asdict(item) for item in self.scenarios],
        }


@dataclass(frozen=True)
class _ScenarioSpec:
    key: str
    title: str
    session_id: str
    message: str
    check: Callable[[ScenarioOutcome], list[str]]


def _expect_shared(outcome: ScenarioOutcome) -> list[str]:
    failures: list[str] = []
    if not outcome.events or outcome.events[-1] != "done":
        failures.append("最后事件不是 done")
    if outcome.events and "error" in outcome.events:
        failures.append("流中出现 error")
    if not outcome.final_answer.strip():
        failures.append("最终回答为空")
    return failures


def _check_knowledge(outcome: ScenarioOutcome) -> list[str]:
    failures = _expect_shared(outcome)
    if outcome.intent != "退款退货":
        failures.append(f"intent={outcome.intent!r}")
    if outcome.route != "退款售后":
        failures.append(f"route={outcome.route!r}")
    if not outcome.forced_rag:
        failures.append("forced_rag 未发生")
    if outcome.gate_passed is not True:
        failures.append(f"gate_passed={outcome.gate_passed!r}")
    if outcome.sources < 1:
        failures.append(f"sources={outcome.sources}")
    if not re.search(r"\[\d+\]", outcome.final_answer):
        failures.append("最终回答没有引用编号")
    if "sources_before_token" not in outcome.evidence:
        failures.append("sources 未在首个 token 前发送")
    if outcome.agent_steps != 1:
        failures.append(f"agent_steps={outcome.agent_steps}")
    if outcome.tools:
        failures.append(f"tools={outcome.tools!r}")
    if outcome.stop_reason != "agent_answered":
        failures.append(f"stop_reason={outcome.stop_reason!r}")
    return failures


def _check_order(outcome: ScenarioOutcome) -> list[str]:
    failures = _expect_shared(outcome)
    if outcome.intent != "物流":
        failures.append(f"intent={outcome.intent!r}")
    if outcome.route != "业务数据类":
        failures.append(f"route={outcome.route!r}")
    if outcome.forced_rag:
        failures.append("业务数据类不应强制检索")
    if outcome.gate_passed is not None:
        failures.append(f"gate_passed={outcome.gate_passed!r}")
    expected_tools = ("query_order", "query_logistics")
    if outcome.tools != expected_tools:
        failures.append(f"tools={outcome.tools!r}")
    if outcome.agent_steps <= 1:
        failures.append(f"agent_steps={outcome.agent_steps}，没有证明多步 ReAct")
    if outcome.stop_reason != "agent_answered":
        failures.append(f"stop_reason={outcome.stop_reason!r}")
    return failures


def _check_complaint(outcome: ScenarioOutcome) -> list[str]:
    failures = _expect_shared(outcome)
    if outcome.intent != "投诉":
        failures.append(f"intent={outcome.intent!r}")
    if outcome.route != "投诉":
        failures.append(f"route={outcome.route!r}")
    if outcome.agent_model_called:
        failures.append("投诉路径调用了主力 Agent")
    if outcome.agent_steps != 0:
        failures.append(f"agent_steps={outcome.agent_steps}")
    if outcome.actions != ("transfer_human", "create_ticket"):
        failures.append(f"actions={outcome.actions!r}")
    if outcome.tickets != 0:
        failures.append(f"投诉路径写了 {outcome.tickets} 张工单")
    if outcome.stop_reason != "complaint_fixed_reply":
        failures.append(f"stop_reason={outcome.stop_reason!r}")
    return failures


def _check_small_talk(outcome: ScenarioOutcome) -> list[str]:
    failures = _expect_shared(outcome)
    if outcome.intent != "闲聊":
        failures.append(f"intent={outcome.intent!r}")
    if outcome.route != "固定话术":
        failures.append(f"route={outcome.route!r}")
    if outcome.agent_model_called:
        failures.append("闲聊路径调用了主力 Agent")
    if outcome.agent_steps != 0:
        failures.append(f"agent_steps={outcome.agent_steps}")
    if outcome.tools:
        failures.append(f"tools={outcome.tools!r}")
    if outcome.actions:
        failures.append(f"actions={outcome.actions!r}")
    if outcome.stop_reason != "greeting_fixed_reply":
        failures.append(f"stop_reason={outcome.stop_reason!r}")
    return failures


def _check_weak_evidence(outcome: ScenarioOutcome) -> list[str]:
    failures = _expect_shared(outcome)
    if outcome.intent == "其他":
        if outcome.route != "固定话术" or outcome.sources or outcome.agent_steps or outcome.actions:
            failures.append("其他意图未走无查询的固定话术")
        return failures
    if outcome.intent != "退款退货":
        failures.append(f"intent={outcome.intent!r}")
    if outcome.route != "退款售后":
        failures.append(f"route={outcome.route!r}")
    if not outcome.forced_rag:
        failures.append("forced_rag 未发生")
    if outcome.gate_passed is not False:
        failures.append(f"gate_passed={outcome.gate_passed!r}")
    if outcome.sources != 0:
        failures.append(f"弱证据仍发送了 {outcome.sources} 条引用")
    if outcome.tools:
        failures.append(f"弱证据仍调用工具：{outcome.tools!r}")
    if outcome.agent_steps != 0:
        failures.append(f"agent_steps={outcome.agent_steps}")
    if outcome.actions:
        failures.append(f"fallback 不应带动作：{outcome.actions!r}")
    if "转人工" in outcome.final_answer or "建工单" in outcome.final_answer:
        failures.append("弱证据兜底不应声称可以选择动作")
    if not outcome.low_confidence:
        failures.append("低置信度问题池没有本轮记录")
    if outcome.stop_reason not in {
        "knowledge_low_score",
        "knowledge_out_of_scope",
    }:
        failures.append(f"stop_reason={outcome.stop_reason!r}")
    if outcome.stop_reason == "knowledge_out_of_scope":
        if "不在本店售后范围" not in outcome.final_answer:
            failures.append("超范围兜底没有说明范围")
        if "商品型号" in outcome.final_answer:
            failures.append("超范围兜底不应该要求补充商品型号")
    return failures


SPECS: tuple[_ScenarioSpec, ...] = (
    _ScenarioSpec(
        key="knowledge",
        title="知识问题：强制检索、过闸、引用",
        session_id="ch05-offline-knowledge",
        message="退款多久到账？",
        check=_check_knowledge,
    ),
    _ScenarioSpec(
        key="order",
        title="订单 1001：先查订单再查物流",
        session_id="ch05-offline-order",
        message="订单 1001 的物流到哪了？",
        check=_check_order,
    ),
    _ScenarioSpec(
        key="complaint",
        title="投诉：固定回复与两个独立动作",
        session_id="ch05-offline-complaint",
        message="我要投诉这次售后。",
        check=_check_complaint,
    ),
    _ScenarioSpec(
        key="small_talk",
        title="闲聊：固定回复，不进入 Agent",
        session_id="ch05-offline-small-talk",
        message="你好",
        check=_check_small_talk,
    ),
    _ScenarioSpec(
        key="weak_evidence",
        title="弱证据：闸门短路、无引用、写问题池",
        session_id="ch05-offline-weak-evidence",
        message="火星殖民地的退款政策是什么？",
        check=_check_weak_evidence,
    ),
)


def _count_rows(app, model: type, conversation_id: str) -> int:
    with app.state.database.session() as session:
        return int(
            session.scalar(
                select(func.count()).select_from(model).where(
                    model.conversation_id == conversation_id
                )
            )
            or 0
        )


def _token_indexes(events: Sequence[tuple[str | None, dict[str, Any]]]) -> list[int]:
    return [index for index, (name, _) in enumerate(events) if name == "token"]


def _run_scenarios(
    client: TestClient,
    app,
    specs: Sequence[_ScenarioSpec],
    *,
    mode: str,
) -> AcceptanceReport:
    from tests.helpers import parse_sse

    outcomes: list[ScenarioOutcome] = []
    for spec in specs:
        response = client.post(
            "/chat/stream",
            json={"message": spec.message, "session_id": spec.session_id},
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"{spec.key} 的 /chat/stream 返回 {response.status_code}：{response.text}"
            )
        events = parse_sse(response.text)
        snapshot = client.portal.call(
            app.state.agent_runtime.graph.aget_state,
            {"configurable": {"thread_id": spec.session_id}},
        )
        state = dict(snapshot.values)
        trace = dict(state.get("trace") or {})
        gate = dict(trace.get("evidence_gate") or trace.get("gate") or {})
        actions_event = next(
            (data for name, data in events if name == "actions"),
            {},
        )
        actions = tuple(
            str(item.get("type"))
            for item in actions_event.get("items", [])
            if isinstance(item, dict) and item.get("type")
        )
        tool_entries = list(trace.get("agent_tools") or [])
        tools = tuple(str(item.get("name")) for item in tool_entries)
        sources_event = next(
            (data for name, data in events if name == "sources"),
            {},
        )
        source_items = sources_event.get("sources") or []
        source_index = next(
            (index for index, (name, _) in enumerate(events) if name == "sources"),
            None,
        )
        tokens = _token_indexes(events)
        evidence: list[str] = []
        if source_index is not None and tokens and source_index < tokens[0]:
            evidence.append("sources_before_token")
        if "actions" in [name for name, _ in events]:
            action_index = next(
                index for index, (name, _) in enumerate(events) if name == "actions"
            )
            done_index = next(
                (index for index, (name, _) in enumerate(events) if name == "done"),
                len(events),
            )
            if tokens and action_index > tokens[-1] and action_index < done_index:
                evidence.append("actions_after_token_before_done")
        outcome = ScenarioOutcome(
            key=spec.key,
            title=spec.title,
            message=spec.message,
            intent=state.get("intent"),
            route=state.get("route"),
            forced_rag=bool(trace.get("forced_rag") is True),
            gate_passed=gate.get("passed"),
            gate_reason=gate.get("reason"),
            agent_steps=int(state.get("agent_steps") or 0),
            tools=tools,
            actions=actions,
            stop_reason=state.get("stop_reason"),
            sources=len(source_items) if isinstance(source_items, list) else 0,
            low_confidence=_count_rows(
                app, LowConfidenceQuestion, spec.session_id
            ) > 0,
            tickets=_count_rows(app, Ticket, spec.session_id),
            agent_model_called=int(state.get("agent_steps") or 0) > 0,
            final_answer=str(state.get("final_answer") or ""),
            events=tuple(str(name) for name, _ in events),
            evidence=tuple(evidence),
            passed=False,
            failures=(),
        )
        failures = tuple(spec.check(outcome))
        outcomes.append(
            ScenarioOutcome(
                **{
                    **asdict(outcome),
                    "passed": not failures,
                    "failures": failures,
                }
            )
        )
    return AcceptanceReport(mode=mode, scenarios=tuple(outcomes))


def run_offline_acceptance() -> AcceptanceReport:
    """在临时 SQLite、内存知识报告和假模型上跑真实编译图与 HTTP SSE。"""

    from tests.fakes import FakeChatModel
    from app.tools.business import query_logistics, query_order
    from app.tools.registry import ToolSpec

    tracking_no = str(query_order.invoke({"order_id": "1001"})["tracking_no"])
    model = FakeChatModel(
        structured_queue=[
            {"intent": "退款退货", "confidence": 0.95},
            {"intent": "物流", "confidence": 0.95},
            {"intent": "投诉", "confidence": 0.95},
            {"intent": "闲聊", "confidence": 0.95},
            {"intent": "退款退货", "confidence": 0.95},
        ],
        turns=[
            {"text": "退款在 1 到 3 个工作日到账。[1]"},
            {
                "tool_calls": [
                    {
                        "id": "offline-order",
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                    }
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "offline-logistics",
                        "name": "query_logistics",
                        "args": {"tracking_no": tracking_no},
                    }
                ]
            },
            {"text": "订单 1001 正在运输中，物流单号已按订单结果查询。"},
        ],
    )
    with tempfile.TemporaryDirectory(prefix="customer-service-ch05-") as directory:
        root = Path(directory)
        settings = Settings(
            _env_file=None,
            llm_base_url="http://offline.test/v1",
            evidence_selfcheck=False,
            evidence_confidence_threshold=None,
            flywheel_dir=root / "flywheel",
            llm_api_key="offline-key",
            llm_model="offline-model",
            model_context_window=128000,
            intent_backend="chat",
            intent_model="",
            embedding_api_key="offline-embedding-key",
            database_url=f"sqlite+pysqlite:///{root / 'business.sqlite'}",
            checkpoint_path=root / "checkpoints.sqlite",
            knowledge_dir=root / "knowledge",
            retrieval_strategy="hybrid_rerank",
        )
        app = create_app(settings, chat_model=model, intent_model=model,
                         summary_model=FakeChatModel(fail=True))
        Base.metadata.create_all(app.state.database.engine)
        knowledge = _ScriptedKnowledge([_strong_report(), _weak_report()])
        app.state.knowledge = knowledge

        async def discover():
            return [ToolSpec(query_logistics, "查物流", source="mcp", mcp_server="logistics")]

        app.state.tool_registry.discover = discover
        with TestClient(app) as client:
            report = _run_scenarios(client, app, SPECS, mode="offline")
        if len(knowledge.queries) != 2:
            raise RuntimeError(f"离线验收应检索 2 次，实际 {len(knowledge.queries)} 次")
        return report


def run_live_acceptance() -> AcceptanceReport:
    """真实模型、Milvus、MySQL 模式；必须由用户明确授权后手动执行。"""

    from app.config import load_settings

    app = create_app(load_settings())
    suffix = datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid4().hex[:6]
    specs = tuple(
        _ScenarioSpec(
            key=spec.key,
            title=spec.title,
            session_id=f"ch05-live-{spec.key}-{suffix}",
            message=spec.message,
            check=spec.check,
        )
        for spec in SPECS
    )
    with TestClient(app) as client:
        return _run_scenarios(client, app, specs, mode="live")


def render_report(report: AcceptanceReport) -> str:
    lines = [
        "第五章五场景验收",
        f"模式：{report.mode}",
    ]
    if report.mode == "offline":
        lines.append(
            "说明：使用离线确定性假模型、固定知识报告和临时 SQLite；"
            "不代表真实模型、Milvus 或 MySQL 验收。"
        )
    lines.append("")
    for index, item in enumerate(report.scenarios, 1):
        status = "PASS" if item.passed else "FAIL"
        gate = (
            "未应用"
            if item.gate_passed is None
            else ("通过" if item.gate_passed else "未通过")
        )
        lines.extend(
            [
                f"[{index}] {item.title}  {status}",
                f"intent={item.intent} route={item.route} "
                f"forced_rag={item.forced_rag} gate={gate} "
                f"agent_steps={item.agent_steps}",
                f"tools={' → '.join(item.tools) or '无'} "
                f"actions={' → '.join(item.actions) or '无'} "
                f"stop_reason={item.stop_reason}",
                f"sources={item.sources} tickets={item.tickets} "
                f"low_confidence={'是' if item.low_confidence else '否'} "
                f"events={','.join(item.events)}",
                f"final_answer={item.final_answer}",
            ]
        )
        if item.failures:
            lines.append("失败：" + "；".join(item.failures))
        lines.append("")
    lines.append(
        f"汇总：{report.passed_count}/{len(report.scenarios)} 通过"
    )
    return "\n".join(lines).rstrip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="第五章五场景验收；默认离线，真实上游必须显式开启。"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="使用真实模型、Milvus 和 MySQL；需要用户授权且会写真实会话审计",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="确认已经获得真实上游与业务写入授权",
    )
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument(
        "--report-json",
        type=Path,
        help="同时把 JSON 结果写入指定文件",
    )
    args = parser.parse_args(argv)
    if args.live and not args.confirm_live:
        parser.error("--live 需要同时传 --confirm-live；真实模型、Milvus、MySQL 需用户授权")
    if args.confirm_live and not args.live:
        parser.error("--confirm-live 只能与 --live 一起使用")

    report = run_live_acceptance() if args.live else run_offline_acceptance()
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
