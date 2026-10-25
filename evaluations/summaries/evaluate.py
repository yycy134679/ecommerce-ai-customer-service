from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DATASET = Path(__file__).with_name("samples.jsonl")
ENTITY_FIELDS = ("order_ids", "phone_numbers", "products", "needs", "unresolved")
PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ORDER_PATTERN = re.compile(
    r"订单(?:号)?\s*(?:为|是|[:：])?\s*([A-Za-z]{0,4}[-_]?\d{4,})",
    re.IGNORECASE,
)
GREETING_PATTERN = re.compile(
    r"(?:你好|您好|亲爱的|感谢您咨询|谢谢咨询|很高兴为您服务|欢迎咨询)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SummarySample:
    id: str
    previous_summary: str | None
    dialogue: tuple[dict[str, str], ...]
    entities: dict[str, tuple[str, ...]]
    facts: tuple[dict[str, Any], ...]
    forbidden_terms: tuple[str, ...]
    min_length: int
    max_length: int
    recorded_output: str


def _string_list(value: Any, *, field: str, line_number: int) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"数据集第 {line_number} 行的 {field} 必须是字符串数组")
    return tuple(item.strip() for item in value if item.strip())


def load_samples(path: str | Path = DEFAULT_DATASET) -> list[SummarySample]:
    """读取并校验摘要标注；每行必须有完整实体槽位和可自检的示例输出。"""

    samples: list[SummarySample] = []
    seen_ids: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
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
            if not sample_id or sample_id in seen_ids:
                raise ValueError(f"数据集第 {line_number} 行的 id 为空或重复")
            dialogue = payload.get("dialogue")
            if not isinstance(dialogue, list) or not dialogue:
                raise ValueError(f"数据集第 {line_number} 行的 dialogue 必须是非空数组")
            normalized_dialogue: list[dict[str, str]] = []
            for message in dialogue:
                if not isinstance(message, dict):
                    raise ValueError(f"数据集第 {line_number} 行的对话项必须是对象")
                role = str(message.get("role") or "")
                content = str(message.get("content") or "").strip()
                if role not in {"user", "assistant"} or not content:
                    raise ValueError(
                        f"数据集第 {line_number} 行的对话只允许非空 user/assistant 消息"
                    )
                normalized_dialogue.append({"role": role, "content": content})
            entities = payload.get("entities")
            if not isinstance(entities, dict):
                raise ValueError(f"数据集第 {line_number} 行的 entities 必须是对象")
            missing = [field for field in ENTITY_FIELDS if field not in entities]
            if missing:
                raise ValueError(
                    f"数据集第 {line_number} 行缺少实体字段：{', '.join(missing)}"
                )
            normalized_entities = {
                field: _string_list(
                    entities[field], field=f"entities.{field}", line_number=line_number
                )
                for field in ENTITY_FIELDS
            }
            raw_facts = payload.get("facts")
            if not isinstance(raw_facts, list) or not raw_facts:
                raise ValueError(f"数据集第 {line_number} 行的 facts 必须是非空数组")
            facts: list[dict[str, Any]] = []
            for index, fact in enumerate(raw_facts, 1):
                if not isinstance(fact, dict):
                    raise ValueError(
                        f"数据集第 {line_number} 行第 {index} 个 facts 项必须是对象"
                    )
                name = str(fact.get("name") or "").strip()
                alternatives = _string_list(
                    fact.get("any"),
                    field=f"facts[{index}].any",
                    line_number=line_number,
                )
                if not name or not alternatives:
                    raise ValueError(
                        f"数据集第 {line_number} 行第 {index} 个 facts 项缺少名称或同义表达"
                    )
                facts.append({"name": name, "any": alternatives})
            minimum = payload.get("min_length")
            maximum = payload.get("max_length")
            if (
                not isinstance(minimum, int)
                or not isinstance(maximum, int)
                or minimum < 1
                or maximum < minimum
            ):
                raise ValueError(f"数据集第 {line_number} 行的长度范围无效")
            recorded_output = payload.get("recorded_output")
            if not isinstance(recorded_output, str) or not recorded_output.strip():
                raise ValueError(
                    f"数据集第 {line_number} 行的 recorded_output 必须是非空 JSON 字符串"
                )
            samples.append(
                SummarySample(
                    id=sample_id,
                    previous_summary=(
                        str(payload["previous_summary"]).strip()
                        if payload.get("previous_summary") is not None
                        else None
                    ),
                    dialogue=tuple(normalized_dialogue),
                    entities=normalized_entities,
                    facts=tuple(facts),
                    forbidden_terms=_string_list(
                        payload.get("forbidden_terms"),
                        field="forbidden_terms",
                        line_number=line_number,
                    ),
                    min_length=minimum,
                    max_length=maximum,
                    recorded_output=recorded_output,
                )
            )
            seen_ids.add(sample_id)
    if not samples:
        raise ValueError("数据集为空")
    populated = {
        field: any(sample.entities[field] for sample in samples)
        for field in ENTITY_FIELDS
    }
    missing_types = [field for field, present in populated.items() if not present]
    if missing_types:
        raise ValueError(f"样例集没有覆盖这些实体类型：{', '.join(missing_types)}")
    return samples


def _strict_object(raw: str) -> dict[str, str]:
    duplicate: str | None = None

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicate
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                duplicate = key
            result[key] = value
        return result

    parsed = json.loads(raw, object_pairs_hook=reject_duplicates)
    if duplicate is not None:
        raise ValueError(f"JSON 字段重复：{duplicate}")
    if not isinstance(parsed, dict):
        raise ValueError("输出必须是 JSON 对象")
    if set(parsed) != {"summary"}:
        raise ValueError("输出只能包含 summary 字段")
    if not isinstance(parsed["summary"], str) or not parsed["summary"].strip():
        raise ValueError("summary 必须是非空字符串")
    return {"summary": parsed["summary"].strip()}


def _normalized(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def score_summary(sample: SummarySample, raw: str) -> dict[str, Any]:
    """按公开输出边界检查 JSON、实体、关键事实、长度和寒暄。"""

    errors: list[str] = []
    checks = {
        "strict_json": False,
        "entities_not_invented": False,
        "key_facts": False,
        "length": False,
        "no_greeting": False,
    }
    summary = ""
    try:
        parsed = _strict_object(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        errors.append(f"严格 JSON 检查失败：{exc}")
    else:
        checks["strict_json"] = True
        summary = parsed["summary"]
        order_ids = {
            item.casefold() for item in ORDER_PATTERN.findall(summary)
        }
        phones = set(PHONE_PATTERN.findall(summary))
        allowed_orders = {item.casefold() for item in sample.entities["order_ids"]}
        allowed_phones = set(sample.entities["phone_numbers"])
        invented_orders = sorted(order_ids - allowed_orders)
        invented_phones = sorted(phones - allowed_phones)
        normalized_summary = _normalized(summary)
        forbidden = [
            term
            for term in sample.forbidden_terms
            if _normalized(term) in normalized_summary
        ]
        if invented_orders:
            errors.append(f"编造订单号：{', '.join(invented_orders)}")
        if invented_phones:
            errors.append(f"编造手机号：{', '.join(invented_phones)}")
        if forbidden:
            errors.append(f"出现禁用实体：{', '.join(forbidden)}")
        checks["entities_not_invented"] = not (
            invented_orders or invented_phones or forbidden
        )

        missing_facts = [
            str(fact["name"])
            for fact in sample.facts
            if not any(_normalized(term) in normalized_summary for term in fact["any"])
        ]
        if missing_facts:
            errors.append(f"缺少关键事实：{', '.join(missing_facts)}")
        checks["key_facts"] = not missing_facts

        length = len(summary)
        checks["length"] = sample.min_length <= length <= sample.max_length
        if not checks["length"]:
            errors.append(
                f"长度 {length} 不在 {sample.min_length}–{sample.max_length} 字范围内"
            )

        greeting = GREETING_PATTERN.search(summary)
        checks["no_greeting"] = greeting is None
        if greeting:
            errors.append(f"保留寒暄：{greeting.group(0)}")

    return {
        "id": sample.id,
        "passed": all(checks.values()),
        "checks": checks,
        "errors": errors,
        "summary": summary,
        "raw_output": raw,
    }


def summarize_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    check_names = (
        "strict_json",
        "entities_not_invented",
        "key_facts",
        "length",
        "no_greeting",
    )
    return {
        "total": total,
        "passed": sum(bool(item["passed"]) for item in results),
        "pass_rate": (
            sum(bool(item["passed"]) for item in results) / total if total else 0.0
        ),
        "checks": {
            name: {
                "passed": sum(bool(item["checks"][name]) for item in results),
                "rate": (
                    sum(bool(item["checks"][name]) for item in results) / total
                    if total
                    else 0.0
                ),
            }
            for name in check_names
        },
    }


def build_summary_messages(sample: SummarySample) -> list[Any]:
    """构造摘要模型输入；生产提示词在真实模式内延迟导入。"""

    from langchain_core.messages import HumanMessage

    from app.services.summary import SUMMARY_PROMPT

    payload = {
        "earlier_summary": sample.previous_summary,
        "dialogue": list(sample.dialogue),
    }
    content = (
        SUMMARY_PROMPT.rstrip()
        + "\n\n待压缩输入（JSON 数据）：\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return [HumanMessage(content=content)]


async def run_real_model(samples: Sequence[SummarySample]) -> list[dict[str, Any]]:
    """显式真实模式：只通过集中工厂构造摘要模型。"""

    from app.config import load_settings
    from app.model import build_summary_model

    model = build_summary_model(load_settings())
    results: list[dict[str, Any]] = []
    for sample in samples:
        try:
            response = await model.ainvoke(build_summary_messages(sample))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            results.append(
                {
                    "id": sample.id,
                    "passed": False,
                    "checks": {
                        "strict_json": False,
                        "entities_not_invented": False,
                        "key_facts": False,
                        "length": False,
                        "no_greeting": False,
                    },
                    "errors": [f"模型调用失败：{type(exc).__name__}: {exc}"],
                    "summary": "",
                    "raw_output": "",
                }
            )
            break
        content = response.content
        raw = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        results.append(score_summary(sample, raw))
    return results


def render(payload: dict[str, Any]) -> str:
    metrics = payload["metrics"]
    lines = [
        f"模式：{'真实模型' if payload['mode'] == 'real_model' else '离线样例自检'}",
        f"通过：{metrics['passed']}/{metrics['total']}（{metrics['pass_rate']:.1%}）",
    ]
    for name, value in metrics["checks"].items():
        lines.append(f"{name}：{value['passed']}/{metrics['total']}")
    failures = [item for item in payload["results"] if not item["passed"]]
    lines.append(f"失败样例：{len(failures)} 条")
    for item in failures:
        lines.append(f"[{item['id']}] {'；'.join(item['errors'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="评估会话摘要输出；默认离线自检，真实模型必须显式授权。"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--allow-real-model",
        action="store_true",
        help="允许联网调用 build_summary_model；会读取 .env 并产生费用",
    )
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 报告")
    parser.add_argument("--output", type=Path, help="保存 JSON 报告；已有文件不覆盖")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("报告已存在，请换一个输出路径，旧报告不会覆盖")

    samples = load_samples(args.dataset)
    mode = "real_model" if args.allow_real_model else "offline_self_check"
    if args.allow_real_model:
        results = asyncio.run(run_real_model(samples))
    else:
        results = [score_summary(sample, sample.recorded_output) for sample in samples]
    metrics = summarize_results(results)
    model_failed = any(
        any(error.startswith("模型调用失败") for error in item["errors"])
        for item in results
    )
    payload = {
        "status": "model_failed" if model_failed else (
            "completed" if metrics["passed"] == metrics["total"] else "failed"
        ),
        "mode": mode,
        "dataset": str(args.dataset),
        "metrics": metrics,
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render(payload))
    return 0 if payload["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
