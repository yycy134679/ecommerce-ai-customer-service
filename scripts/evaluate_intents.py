from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.agent.state import ConversationState
from app.agent.workflow import IntentDecision, IntentLabel, WorkflowNodes


INTENT_LABELS: tuple[str, ...] = tuple(item.value for item in IntentLabel)
ERROR_OUTCOME = "<错误>"
DEFAULT_DATASET = Path("evaluations/intents/ch05-intents.jsonl")


@dataclass(frozen=True)
class IntentSample:
    """一条带标注的分类样例；history 只放本轮之前的对话。"""

    id: str
    text: str
    label: str
    history: tuple[dict[str, str], ...] = ()
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntentPrediction:
    """分类器原始结果；label 可以保留无效值，指标计算会归为错误。"""

    label: str | None
    error: str | None = None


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

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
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
    return IntentReport(
        total=total,
        correct=correct,
        accuracy=correct / total if total else 0.0,
        per_class=per_class,
        confusion=confusion,
        errors=tuple(errors),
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
            "trace": {},
        },
    )


async def run_workflow_evaluation(
    samples: Sequence[IntentSample], workflow: WorkflowNodes
) -> list[IntentPrediction]:
    """逐条调用生产节点的 classify_intent，保持提示、schema 和兜底一致。"""

    predictions: list[IntentPrediction] = []
    for sample in samples:
        update = await workflow.classify_intent(state_for_sample(sample))
        trace = dict(update.get("trace") or {})
        label = update.get("intent")
        if label is None:
            predictions.append(
                IntentPrediction(
                    label=None,
                    error=str(trace.get("intent_error") or "分类器未返回有效意图"),
                )
            )
        else:
            predictions.append(IntentPrediction(label=str(label)))
    return predictions


def render_report(report: IntentReport, *, mode: str) -> str:
    lines = [f"模式：{mode}"]
    if "离线" in mode or "假模型" in mode:
        lines.append("说明：假模型结果只用于验证流程和指标计算，不代表真实模型效果。")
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
    """离线假模型：固定轮流返回七类，只验证评估流程，不读取金标。"""

    def __init__(self) -> None:
        self._index = 0

    def with_structured_output(
        self, schema: type, *, method: str = "json_schema", **kwargs: Any
    ) -> RunnableLambda:
        async def run(_: Any) -> Any:
            label = INTENT_LABELS[self._index % len(INTENT_LABELS)]
            self._index += 1
            return schema(intent=label)

        return RunnableLambda(run)


def _workflow(model: Any) -> WorkflowNodes:
    return WorkflowNodes(
        model=model,
        knowledge=cast(Any, None),
        database=cast(Any, None),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="用标注集评估七类主意图；真实模型默认不运行。"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="用固定序列假模型验证指标计算，结果不代表真实模型",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="调用 .env 配置的真实聊天模型；需要用户事先授权并产生费用",
    )
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)
    if args.dry_run and args.live:
        parser.error("--dry-run 与 --live 不能同时使用")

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
        from app.model import build_chat_model

        workflow = _workflow(build_chat_model(load_settings()))
        mode = "真实 WorkflowNodes.classify_intent"
    predictions = asyncio.run(run_workflow_evaluation(samples, workflow))
    report = evaluate_predictions(samples, predictions)
    if args.json:
        payload = {
            "mode": mode,
            "dataset": str(args.dataset),
            "offline_dry_run": bool(args.dry_run),
            **report.as_dict(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"数据集：{args.dataset}")
        print(render_report(report, mode=mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
