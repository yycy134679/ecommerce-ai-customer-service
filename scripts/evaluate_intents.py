from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.agent.state import ConversationState, reset_turn_fields
from app.agent.query import CoreferenceDecision
from app.knowledge.understanding import QueryExpansion
from app.agent.workflow import IntentLabel, WorkflowNodes


INTENT_LABELS: tuple[str, ...] = tuple(item.value for item in IntentLabel)
ERROR_OUTCOME = "<错误>"
DEFAULT_DATASET = Path("evaluations/original/intents.jsonl")


@dataclass(frozen=True)
class IntentSample:
    """一条带标注的分类样例；history 只放本轮之前的对话。"""

    id: str
    text: str
    label: str
    history: tuple[dict[str, str], ...] = ()
    note: str = ""
    resolved_contains: tuple[str, ...] = ()
    resolved_forbidden: tuple[str, ...] = ()
    preserve_original: bool = False
    check_order: bool = False
    order_id: str | None = None
    about_specific_order: bool | None = None
    expand: bool = False
    order_data: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntentPrediction:
    """分类器原始结果；label 可以保留无效值，指标计算会归为错误。"""

    label: str | None
    error: str | None = None
    confidence: float | None = None
    resolved_query: str = ""
    order_id: str | None = None
    about_specific_order: bool | None = None
    coreference_correct: bool | None = None
    expansion_queries: tuple[str, ...] | None = None
    expansion_error: str | None = None
    classification_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ErrorExample:
    sample_id: str
    text: str
    expected: str
    predicted: str
    error: str
    note: str


@dataclass(frozen=True)
class IntentReport:
    total: int
    correct: int
    accuracy: float
    per_class: dict[str, dict[str, float | int]]
    confusion: dict[str, dict[str, int]]
    errors: tuple[ErrorExample, ...]
    json_parse_rate: float
    other_recall: float | None
    coreference_accuracy: float | None
    expansion_three_rate: float | None
    details: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "json_parse_rate": self.json_parse_rate,
            "other_recall": self.other_recall,
            "coreference_accuracy": self.coreference_accuracy,
            "expansion_three_rate": self.expansion_three_rate,
            "details": list(self.details),
            "per_class": self.per_class,
            "confusion": self.confusion,
            "errors": [asdict(item) for item in self.errors],
        }


def _read_history(raw: Any, *, line_number: int) -> tuple[dict[str, str], ...]:
    if raw in (None, []):
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"数据集第 {line_number} 行的 history 必须是数组")
    history: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"数据集第 {line_number} 行的 history 项必须是对象")
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            raise ValueError(
                f"数据集第 {line_number} 行的 history 只允许非空的 user/assistant 消息"
            )
        history.append({"role": role, "content": content})
    return tuple(history)


def load_intent_dataset(path: str | Path = DEFAULT_DATASET) -> list[IntentSample]:
    """读取 JSONL 并拒绝未知金标、空文本和重复 id。"""

    dataset_path = Path(path)
    samples: list[IntentSample] = []
    seen_ids: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"数据集第 {line_number} 行不是有效 JSON：{exc.msg}"
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(f"数据集第 {line_number} 行必须是 JSON 对象")
            sample_id = str(payload.get("id") or "").strip()
            text = str(payload.get("text") or "").strip()
            label = str(payload.get("label") or "").strip()
            if not sample_id or not text:
                raise ValueError(f"数据集第 {line_number} 行缺少 id 或 text")
            if sample_id in seen_ids:
                raise ValueError(f"数据集第 {line_number} 行 id 重复：{sample_id}")
            if label not in INTENT_LABELS:
                raise ValueError(
                    f"数据集第 {line_number} 行有未知意图标签：{label or '<空>'}"
                )
            samples.append(
                IntentSample(
                    id=sample_id,
                    text=text,
                    label=label,
                    history=_read_history(
                        payload.get("history"), line_number=line_number
                    ),
                    note=str(payload.get("note") or "").strip(),
                    resolved_contains=tuple(payload.get("resolved_contains", [])),
                    resolved_forbidden=tuple(payload.get("resolved_forbidden", [])),
                    preserve_original=bool(payload.get("preserve_original", False)),
                    check_order="order_id" in payload,
                    order_id=payload.get("order_id"),
                    about_specific_order=payload.get("about_specific_order"),
                    expand=bool(payload.get("expand", False)),
                    order_data=payload.get("order_data"),
                )
            )
            seen_ids.add(sample_id)
    if not samples:
        raise ValueError("数据集为空")
    return samples


def _outcome(prediction: IntentPrediction) -> str:
    if prediction.error or prediction.label not in INTENT_LABELS:
        return ERROR_OUTCOME
    return str(prediction.label)


def evaluate_predictions(
    samples: Sequence[IntentSample], predictions: Sequence[IntentPrediction]
) -> IntentReport:
    """计算总准确率、逐类准确率、混淆矩阵和错误样例。"""

    if len(samples) != len(predictions):
        raise ValueError("样例数与预测数不一致")
    confusion = {
        label: {column: 0 for column in (*INTENT_LABELS, ERROR_OUTCOME)}
        for label in INTENT_LABELS
    }
    per_class = {
        label: {"correct": 0, "total": 0, "accuracy": 0.0}
        for label in INTENT_LABELS
    }
    errors: list[ErrorExample] = []
    correct = 0
    for sample, prediction in zip(samples, predictions):
        outcome = _outcome(prediction)
        confusion[sample.label][outcome] += 1
        per_class[sample.label]["total"] += 1
        is_correct = (
            prediction.error is None
            and prediction.label == sample.label
            and outcome != ERROR_OUTCOME
        )
        if is_correct:
            correct += 1
            per_class[sample.label]["correct"] += 1
            continue
        if prediction.error:
            error_text = prediction.error
        elif prediction.label not in INTENT_LABELS:
            error_text = f"无效标签：{prediction.label}"
        else:
            error_text = f"预测为 {prediction.label}"
        errors.append(
            ErrorExample(
                sample_id=sample.id,
                text=sample.text,
                expected=sample.label,
                predicted=outcome,
                error=error_text,
                note=sample.note,
            )
        )
    for label, values in per_class.items():
        total = int(values["total"])
        values["accuracy"] = int(values["correct"]) / total if total else 0.0
    total = len(samples)
    checked = [item.coreference_correct for item in predictions if item.coreference_correct is not None]
    expansions = [item.expansion_queries for item in predictions if item.expansion_queries is not None]
    other_total = int(per_class["其他"]["total"])
    return IntentReport(
        total=total,
        correct=correct,
        accuracy=correct / total if total else 0.0,
        per_class=per_class,
        confusion=confusion,
        errors=tuple(errors),
        json_parse_rate=sum(_outcome(item) != ERROR_OUTCOME for item in predictions) / total if total else 0.0,
        other_recall=int(per_class["其他"]["correct"]) / other_total if other_total else None,
        coreference_accuracy=sum(checked) / len(checked) if checked else None,
        expansion_three_rate=sum(len(items) == 3 for items in expansions) / len(expansions) if expansions else None,
        details=tuple({"id": sample.id, "text": sample.text, "expected": sample.label, **asdict(prediction)}
                      for sample, prediction in zip(samples, predictions)),
    )


def state_for_sample(sample: IntentSample) -> ConversationState:
    messages: list[BaseMessage] = []
    for item in sample.history:
        cls = HumanMessage if item["role"] == "user" else AIMessage
        messages.append(cls(content=item["content"]))
    messages.append(HumanMessage(content=sample.text))
    return cast(
        ConversationState,
        {
            "messages": messages,
            "user_message": sample.text,
            **reset_turn_fields(),
        },
    )


async def run_workflow_evaluation(
    samples: Sequence[IntentSample], workflow: WorkflowNodes
) -> list[IntentPrediction]:
    """复用生产指代消解、分类和扩写，不运行 Agent 或写业务数据库。"""
    predictions: list[IntentPrediction] = []
    for sample in samples:
        state = state_for_sample(sample)
        state.update(await workflow.resolve_coreference(state))
        update = await workflow.classify_intent(state)
        trace = dict(update.get("trace") or {})
        query = state["resolved_query"]
        checked = bool(sample.resolved_contains or sample.resolved_forbidden or sample.preserve_original
                       or sample.check_order or sample.about_specific_order is not None)
        coreference_ok = None
        if checked:
            coreference_ok = (
                state["trace"].get("coreference_status") == "resolved"
                and all(term in query for term in sample.resolved_contains)
                and not any(term in query for term in sample.resolved_forbidden)
                and (not sample.preserve_original or query == sample.text)
                and (not sample.check_order or state.get("order_id") == sample.order_id)
                and (sample.about_specific_order is None or state.get("about_specific_order") == sample.about_specific_order)
                and not state["trace"].get("order_id_rejected", False)
            )
        expanded, expansion_error = None, None
        if sample.expand:
            expanded = ()
            try:
                raw = await asyncio.wait_for(
                    workflow.understanding.expand_queries(query, sample.order_data),
                    timeout=workflow.retrieval_timeout_seconds,
                )
                expanded = tuple(QueryExpansion.model_validate(raw.get("parsed")).queries)
            except Exception as exc:
                expansion_error = f"{type(exc).__name__}: {exc}"
        predictions.append(IntentPrediction(
            label=update.get("intent"),
            error=trace.get("intent_error") if trace.get("intent_status") == "fallback" else None,
            confidence=update.get("intent_confidence"), resolved_query=query,
            order_id=state.get("order_id"), about_specific_order=state.get("about_specific_order"),
            coreference_correct=coreference_ok, expansion_queries=expanded, expansion_error=expansion_error,
            classification_diagnostics={key: trace.get(key) for key in (
                "intent_backend", "intent_request_model", "intent_actual_model",
                "intent_probabilities", "intent_elapsed_ms", "intent_cost",
                "intent_scope_probability", "intent_scope_action", "intent_candidate",
                "intent_candidate_confidence", "intent_confidence_source", "intent_fallback_used",
                "intent_fallback_model", "intent_primary_error",
            )},
        ))
    return predictions


def render_report(report: IntentReport, *, mode: str) -> str:
    lines = [f"模式：{mode}"]
    if "离线" in mode or "假模型" in mode:
        lines.append("说明：假模型结果只用于验证流程和指标计算，不代表真实模型效果。")
    for label, value in (
        ("JSON 可解析率", report.json_parse_rate), ("其他召回率", report.other_recall),
        ("指代补全正确率", report.coreference_accuracy), ("扩写恰好三条比例", report.expansion_three_rate),
    ):
        lines.append(f"{label}：{value:.1%}" if value is not None else f"{label}：未标注")
    lines.extend(
        [
            f"总准确率：{report.correct}/{report.total}（{report.accuracy:.1%}）",
            "",
            "逐类准确率：",
            "类别\t正确/总数\t准确率",
        ]
    )
    for label in INTENT_LABELS:
        values = report.per_class[label]
        lines.append(
            f"{label}\t{int(values['correct'])}/{int(values['total'])}\t"
            f"{float(values['accuracy']):.1%}"
        )
    columns = (*INTENT_LABELS, ERROR_OUTCOME)
    lines.extend(["", "混淆矩阵（行=标注，列=预测）：", "标注\\预测\t" + "\t".join(columns)])
    for expected in INTENT_LABELS:
        lines.append(
            f"{expected}\t"
            + "\t".join(str(report.confusion[expected][column]) for column in columns)
        )
    lines.extend(["", f"错误样例（{len(report.errors)} 条）："])
    if not report.errors:
        lines.append("无")
    else:
        for item in report.errors:
            lines.append(
                f"[{item.sample_id}] 标注={item.expected} 预测={item.predicted}；"
                f"{item.error}。原话：{item.text}"
            )
            if item.note:
                lines.append(f"  说明：{item.note}")
    return "\n".join(lines)


class _FixedSequenceModel:
    """离线假模型：固定轮流返回九类，只验证评估流程，不读取金标。"""

    def __init__(self) -> None:
        self._index = 0

    def with_structured_output(
        self, schema: type, *, method: str = "json_schema", **kwargs: Any
    ) -> RunnableLambda:
        async def run(messages: Any) -> Any:
            if schema is CoreferenceDecision:
                parsed = schema(resolved_query=json.loads(messages[-1].content)["当前原话"], order_id=None, about_specific_order=False)
                return {"parsed": parsed, "raw": None}
            if schema is QueryExpansion:
                return {"parsed": schema(queries=["退款条件", "售后政策", "申请流程"]), "raw": None}
            label = INTENT_LABELS[self._index % len(INTENT_LABELS)]
            self._index += 1
            return schema(intent=label, confidence=0.8)

        return RunnableLambda(run)


def _workflow(model: Any) -> WorkflowNodes:
    from app.config import Settings
    defaults = {name: field.default for name, field in Settings.model_fields.items() if not field.is_required()}
    settings = Settings(_env_file=None, **{
        **defaults, "llm_base_url": "http://offline.test/v1", "llm_api_key": "offline", "llm_model": "offline",
        "embedding_api_key": "offline", "database_url": "sqlite:///:memory:", "model_context_window": 128000,
    })
    return WorkflowNodes(
        settings=settings,
        model=model,
        knowledge=cast(Any, None),
        database=cast(Any, None),
    )


class IntentPreflightError(RuntimeError):
    """真实分类请求不兼容或不可用，标注集尚未执行。"""


async def run_live_evaluation(
    samples: Sequence[IntentSample], workflow: WorkflowNodes,
) -> list[IntentPrediction]:
    """复用生产分类器做一次探测；成功后才执行标注集。"""
    probe = state_for_sample(IntentSample(id='preflight', text='你好', label='闲聊'))
    update = await workflow.classify_intent(probe)
    trace = update.get('trace') or {}
    if trace.get('intent_status') != 'classified':
        raise IntentPreflightError(trace.get('intent_error') or '分类器未返回有效结构化结果')
    if trace.get('intent_backend') == 'jev_scope' and trace.get('intent_primary_error'):
        raise IntentPreflightError(trace['intent_primary_error'])
    return await run_workflow_evaluation(samples, workflow)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="用标注集评估九类意图、指代消解和退款售后扩写；真实模型默认不运行。"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--task", choices=("intent", "all", "coreference", "expansion", "drift"),
                        default="intent", help="选择原项目题型；默认运行单轮意图分类")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="用固定序列假模型验证指标计算，结果不代表真实模型",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="先探测一次真实分类请求，再评估标注集；需要用户事先授权并产生费用",
    )
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--output", type=Path, help="保存本次 JSON 报告；已有文件不覆盖")
    args = parser.parse_args(argv)
    if args.dry_run and args.live:
        parser.error("--dry-run 与 --live 不能同时使用")
    if args.output and args.output.exists():
        parser.error("报告已存在，请换一个输出路径，旧报告不会覆盖")

    if args.task != "intent":
        from scripts.evaluate_original_queries import main as original_queries_main
        forwarded = ["--task", args.task]
        if args.dataset != DEFAULT_DATASET:
            forwarded.extend(["--dataset", str(args.dataset)])
        if args.dry_run:
            forwarded.append("--dry-run")
        if args.live:
            forwarded.append("--live")
        if args.json:
            forwarded.append("--json")
        if args.output:
            forwarded.extend(["--output", str(args.output)])
        return original_queries_main(forwarded)

    samples = load_intent_dataset(args.dataset)
    counts = {
        label: sum(item.label == label for item in samples) for label in INTENT_LABELS
    }
    if not args.dry_run and not args.live:
        payload = {
            "dataset": str(args.dataset),
            "total": len(samples),
            "per_label": counts,
            "status": "真实模型未运行；加 --live 并取得用户授权后才执行",
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"数据集：{args.dataset}")
            print(f"样例数：{len(samples)}")
            print("分类分布：" + "、".join(f"{key} {value}" for key, value in counts.items()))
            print(payload["status"])
        return 0

    if args.dry_run:
        workflow = _workflow(_FixedSequenceModel())
        mode = "离线假模型演练"
    else:
        from app.config import load_settings
        from app.model import build_chat_model, build_coreference_model, build_intent_model

        settings = load_settings()
        model = build_chat_model(settings)
        workflow = WorkflowNodes(
            model=model, settings=settings, coreference_model=build_coreference_model(settings),
            intent_model=build_intent_model(settings, model),
            knowledge=cast(Any, None), database=cast(Any, None),
            structured_output_method=settings.structured_output_method,
            retrieval_timeout_seconds=settings.retrieval_timeout_seconds,
        )
        mode = "真实生产指代消解、分类和扩写"
    payload: dict[str, Any] = {
        "mode": mode, "dataset": str(args.dataset), "offline_dry_run": bool(args.dry_run),
    }
    report = None
    try:
        predictions = asyncio.run(
            run_live_evaluation(samples, workflow) if args.live
            else run_workflow_evaluation(samples, workflow)
        )
    except IntentPreflightError as exc:
        payload.update(status='preflight_failed', error=str(exc))
    else:
        report = evaluate_predictions(samples, predictions)
        payload.update(
            status="failed" if all(item.error for item in predictions) else "completed",
            **report.as_dict(),
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif report is not None:
        print(f"数据集：{args.dataset}")
        print(render_report(report, mode=mode))
    else:
        print(f"真实模型前置探测失败：{payload['error']}")
        print("未运行标注集。请检查模型服务、模型名和 STRUCTURED_OUTPUT_METHOD。")
    return 0 if payload["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
