"""评估原项目的知识抽取、挖知识、向量召回、工具选择和摘要样例。

默认只检查数据，不读取 .env、不构造模型、不连接外部服务。
``--mode fake`` 用固定假模型跑通五个评估器；``--mode live`` 调用真实服务。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Mapping, Sequence
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.schemas import RequestType


DEFAULT_DATASET_DIR = Path("evaluations/original")
TASKS = ("extract", "mining", "retrieval", "tools", "summary")
CURRENT_REQUEST_TYPE_ORDER = tuple(item.value for item in RequestType)
CURRENT_REQUEST_TYPES = frozenset(CURRENT_REQUEST_TYPE_ORDER)
ORIGINAL_REQUEST_TYPES = ("退款", "换货", "维修", "投诉", "其他")
LEGACY_REQUEST_TYPES = {"退款": ("退货退款", "仅退款")}
NUMBER_PATTERN = re.compile(r"\d{4,}")


@dataclass(frozen=True)
class Bundle:
    extract: tuple[dict[str, Any], ...]
    mining: tuple[dict[str, Any], ...]
    retrieval: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    summary: tuple[dict[str, Any], ...]


def _read_list(path: Path) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少样例文件：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} 不是合法 JSON：{exc.msg}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path.name} 必须是非空数组")
    return data


def _text(value: Any, field: str, sample: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{sample} 的 {field} 必须是非空字符串")
    return value


def _string_list(value: Any, field: str, sample: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list) or (not allow_empty and not value) or any(
        not isinstance(item, str) or not item for item in value
    ):
        label = "字符串数组" if allow_empty else "非空字符串数组"
        raise ValueError(f"{sample} 的 {field} 必须是{label}")
    return tuple(value)


def parse_dialog(dialog: str) -> list[dict[str, str]]:
    """把原项目的 ``user: ...`` 文本转成当前挖知识函数的 messages。"""

    messages: list[dict[str, str]] = []
    for line_no, raw in enumerate(dialog.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        role, separator, content = line.partition(":")
        normalized_role = role.strip().lower()
        normalized_role = {"用户": "user", "顾客": "user", "客服": "assistant"}.get(
            normalized_role, normalized_role
        )
        if not separator or normalized_role not in {"user", "assistant"} or not content.strip():
            raise ValueError(f"对话第 {line_no} 行必须是 user/用户 或 assistant/客服 开头且内容非空")
        messages.append({"role": normalized_role, "content": content.strip()})
    if not messages:
        raise ValueError("对话不能为空")
    return messages


def _validate_extract(data: list[Any]) -> tuple[dict[str, Any], ...]:
    samples: list[dict[str, Any]] = []
    for index, raw in enumerate(data, 1):
        sample = f"extract-{index:02d}"
        if not isinstance(raw, dict):
            raise ValueError(f"{sample} 必须是对象")
        text = _text(raw.get("text"), "text", sample)
        expected = raw.get("expected")
        if not isinstance(expected, dict) or set(expected) != {"order_id", "request_type"}:
            raise ValueError(f"{sample} 的 expected 必须只含 order_id 和 request_type")
        order_id = expected["order_id"]
        if order_id is not None and (not isinstance(order_id, str) or not order_id.strip()):
            raise ValueError(f"{sample} 的 order_id 必须是非空字符串或 null")
        request_type = _text(expected["request_type"], "request_type", sample)
        samples.append({"text": text, "expected": {"order_id": order_id, "request_type": request_type}})
    return tuple(samples)


def _validate_mining(data: list[Any]) -> tuple[dict[str, Any], ...]:
    samples: list[dict[str, Any]] = []
    for index, raw in enumerate(data, 1):
        sample = f"mining-{index:02d}"
        if not isinstance(raw, dict):
            raise ValueError(f"{sample} 必须是对象")
        conversation = _text(raw.get("conversation"), "conversation", sample)
        messages = parse_dialog(conversation)
        contains = raw.get("expect_question_contains")
        expect_empty = raw.get("expect_empty") is True
        if expect_empty == bool(contains):
            raise ValueError(f"{sample} 必须二选一：expect_empty 或 expect_question_contains")
        if contains is not None:
            contains = _text(contains, "expect_question_contains", sample)
        samples.append({"id": sample, "conversation": conversation, "messages": messages,
                        "expect_question_contains": contains, "expect_empty": expect_empty})
    return tuple(samples)


def _validate_retrieval(data: list[Any]) -> tuple[dict[str, Any], ...]:
    samples: list[dict[str, Any]] = []
    for index, raw in enumerate(data, 1):
        sample = f"retrieval-{index:02d}"
        if not isinstance(raw, dict):
            raise ValueError(f"{sample} 必须是对象")
        samples.append({"id": sample, "query": _text(raw.get("query"), "query", sample),
                        "expect_answer_contains": _text(raw.get("expect_answer_contains"),
                                                        "expect_answer_contains", sample)})
    return tuple(samples)


def _validate_tools(data: list[Any]) -> tuple[dict[str, Any], ...]:
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in data:
        if not isinstance(raw, dict):
            raise ValueError("工具样例必须是对象")
        sample_id = _text(raw.get("id"), "id", "工具样例")
        if sample_id in seen:
            raise ValueError(f"工具样例 id 重复：{sample_id}")
        seen.add(sample_id)
        expected = _string_list(raw.get("expected_any"), "expected_any", sample_id)
        comparability = raw.get("comparability", "comparable")
        if comparability not in {"comparable", "not_comparable"}:
            raise ValueError(f"{sample_id} 的 comparability 无效")
        if comparability == "not_comparable":
            _text(raw.get("reason"), "reason", sample_id)
        samples.append({"id": sample_id, "message": _text(raw.get("message"), "message", sample_id),
                        "expected_any": expected, "comparability": comparability,
                        "reason": raw.get("reason")})
    return tuple(samples)


def _validate_summary(data: list[Any]) -> tuple[dict[str, Any], ...]:
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in data:
        if not isinstance(raw, dict):
            raise ValueError("摘要样例必须是对象")
        sample_id = _text(raw.get("id"), "id", "摘要样例")
        if sample_id in seen:
            raise ValueError(f"摘要样例 id 重复：{sample_id}")
        seen.add(sample_id)
        dialog = _text(raw.get("dialog"), "dialog", sample_id)
        parse_dialog(dialog)
        previous = raw.get("previous", "")
        if not isinstance(previous, str):
            raise ValueError(f"{sample_id} 的 previous 必须是字符串")
        minimum, maximum = raw.get("min_length"), raw.get("max_length")
        if not isinstance(minimum, int) or not isinstance(maximum, int) or minimum < 1 or maximum < minimum:
            raise ValueError(f"{sample_id} 的长度范围无效")
        comparability = raw.get("comparability", "comparable")
        if comparability not in {"comparable", "not_comparable"}:
            raise ValueError(f"{sample_id} 的 comparability 无效")
        if comparability == "not_comparable":
            _text(raw.get("reason"), "reason", sample_id)
        samples.append({
            "id": sample_id,
            "name": str(raw.get("name") or sample_id),
            "previous": previous,
            "dialog": dialog,
            "must_include": _string_list(raw.get("must_include"), "must_include", sample_id,
                                         allow_empty=False),
            "must_not_include": _string_list(raw.get("must_not_include"), "must_not_include", sample_id),
            "check_digits_from_source": raw.get("check_digits_from_source") is True,
            "min_length": minimum,
            "max_length": maximum,
            "comparability": comparability,
            "reason": raw.get("reason"),
            "extension_must_include": _string_list(raw.get("extension_must_include", []),
                                                     "extension_must_include", sample_id),
        })
    return tuple(samples)


def load_bundle(directory: str | Path = DEFAULT_DATASET_DIR) -> Bundle:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"样例目录不存在：{root}")
    return Bundle(
        extract=_validate_extract(_read_list(root / "extract_samples.json")),
        mining=_validate_mining(_read_list(root / "mining_samples.json")),
        retrieval=_validate_retrieval(_read_list(root / "retrieval_samples.json")),
        tools=_validate_tools(_read_list(root / "tool_selection_samples.json")),
        summary=_validate_summary(_read_list(root / "summary_samples.json")),
    )


def _tally(details: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"passed": 0, "partial": 0, "failed": 0, "not_comparable": 0}
    for detail in details:
        status = str(detail.get("status"))
        if status in counts:
            counts[status] += 1
    return {"total": len(details), **counts}


def _task_result(task: str, details: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"task": task, **_tally(details), "details": list(details)}


def _consult_definition_change(expected: str, actual: Any) -> dict[str, Any] | None:
    """记录当前新增“咨询”标签造成的解释差异，但不改变原判据。"""

    if expected != "其他" or actual != "咨询":
        return None
    return {
        "kind": "new_consult_category",
        "original_request_types": list(ORIGINAL_REQUEST_TYPES),
        "current_request_types": list(CURRENT_REQUEST_TYPE_ORDER),
        "new_current_label": "咨询",
        "note": "原项目枚举没有“咨询”；当前新增该标签。按原项目“其他”逐字判据，本次仍为未通过，不能改算原口径通过。",
    }


def data_check(bundle: Bundle, tasks: Sequence[str] = TASKS) -> dict[str, Any]:
    """只校验样例与当前口径差异，不调用模型或数据库。"""

    result: dict[str, Any] = {}
    limitations: list[dict[str, str]] = []
    if "extract" in tasks:
        details = []
        for index, sample in enumerate(bundle.extract, 1):
            expected = sample["expected"]["request_type"]
            comparable = expected in CURRENT_REQUEST_TYPES
            detail = {"id": f"extract-{index:02d}", "expected": expected,
                      "request_type_comparable": comparable}
            if not comparable:
                candidates = LEGACY_REQUEST_TYPES.get(expected, ())
                detail["current_candidates"] = list(candidates)
                limitations.append({"task": "extract", "sample": detail["id"], "kind": "legacy_label",
                                    "detail": f"原标签 {expected!r} 不在当前 RequestType 中；"
                                              f"当前枚举为 {', '.join(candidates) or '无对应值'}，本样例只核对 order_id。"})
            details.append(detail)
        result["extract"] = {"total": len(details), "details": details}
    if "mining" in tasks:
        result["mining"] = {"total": len(bundle.mining), "details": [
            {"id": sample["id"], "expect_empty": sample["expect_empty"],
             "expect_question_contains": sample["expect_question_contains"]}
            for sample in bundle.mining
        ]}
    if "retrieval" in tasks:
        result["retrieval"] = {"total": len(bundle.retrieval), "details": [
            {"id": sample["id"], "query": sample["query"],
             "expect_answer_contains": sample["expect_answer_contains"]}
            for sample in bundle.retrieval
        ]}
    if "tools" in tasks:
        details = []
        for sample in bundle.tools:
            details.append({"id": sample["id"], "message": sample["message"],
                            "expected_any": list(sample["expected_any"]),
                            "comparability": sample["comparability"], "reason": sample["reason"]})
            if sample["comparability"] == "not_comparable":
                limitations.append({"task": "tools", "sample": sample["id"], "kind": "route_changed",
                                    "detail": str(sample["reason"])})
        comparable = sum(sample["comparability"] == "comparable" for sample in bundle.tools)
        result["tools"] = {"total": len(details), "comparable": comparable,
                           "not_comparable": len(details) - comparable, "details": details}
    if "summary" in tasks:
        details = []
        for sample in bundle.summary:
            details.append({"id": sample["id"], "name": sample["name"],
                            "comparability": sample["comparability"], "reason": sample["reason"]})
            if sample["comparability"] == "not_comparable":
                limitations.append({"task": "summary", "sample": sample["id"], "kind": "summary_design_changed",
                                    "detail": str(sample["reason"])})
        comparable = sum(sample["comparability"] == "comparable" for sample in bundle.summary)
        result["summary"] = {"total": len(details), "comparable": comparable,
                             "not_comparable": len(details) - comparable, "details": details}
    return {
        "mode": "data_check",
        "tasks": result,
        "limitations": limitations,
        "notes": [
            "挖知识样例把原 conversation 字符串按 user:/assistant: 转成当前 messages 后调用 app.knowledge.mine._extract_batch，对话原文不变。",
            "工具选择只按原脚本的通过条件核对 tool_start 名称；原脚本额外打印的 query_faq keyword 和漏召回不纳入通过条件。",
            "独立召回使用当前 KnowledgeBase 的 dense 策略；期望答案片段沿用原样，但索引内容不是原项目当时的那份集合。",
            "当前 RequestType 在原项目 退款/换货/维修/投诉/其他 基础上新增 退货退款/仅退款/补发/咨询；新增标签不改变原样例的逐字判定。",
        ],
    }


async def evaluate_extract(
    samples: Sequence[Mapping[str, Any]],
    extract: Callable[[str], Awaitable[Any]],
) -> dict[str, Any]:
    details = []
    for index, sample in enumerate(samples, 1):
        detail = {"id": f"extract-{index:02d}", "text": sample["text"],
                  "expected": sample["expected"]}
        try:
            output = await extract(sample["text"])
        except Exception as exc:
            detail.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            details.append(detail)
            continue
        if hasattr(output, "model_dump"):
            output = output.model_dump()
        if not isinstance(output, Mapping):
            detail.update(status="failed", error="抽取结果不是对象")
            details.append(detail)
            continue
        expected_order = sample["expected"]["order_id"]
        expected_type = sample["expected"]["request_type"]
        actual_order = output.get("order_id")
        actual_type = output.get("request_type")
        order_ok = actual_order == expected_order
        comparable = expected_type in CURRENT_REQUEST_TYPES
        type_ok = actual_type == expected_type if comparable else None
        detail.update(actual=dict(output), order_id_passed=order_ok,
                      request_type_comparable=comparable, request_type_passed=type_ok)
        definition_change = _consult_definition_change(expected_type, actual_type)
        if definition_change is not None:
            detail["definition_change"] = definition_change
        if not comparable:
            detail["current_candidates"] = list(LEGACY_REQUEST_TYPES.get(expected_type, ()))
        if not order_ok or (comparable and not type_ok):
            detail["status"] = "failed"
        elif comparable:
            detail["status"] = "passed"
        else:
            detail["status"] = "partial"
        details.append(detail)
    return _task_result("extract", details)


async def evaluate_mining(
    samples: Sequence[Mapping[str, Any]],
    mine: Callable[[str, list[dict[str, str]]], Awaitable[Sequence[str]]],
) -> dict[str, Any]:
    details = []
    for sample in samples:
        detail = {"id": sample["id"], "expect_empty": sample["expect_empty"],
                  "expect_question_contains": sample["expect_question_contains"]}
        try:
            questions = list(await mine(sample["id"], sample["messages"]))
        except Exception as exc:
            detail.update(status="failed", error=f"{type(exc).__name__}: {exc}", questions=[])
            details.append(detail)
            continue
        if sample["expect_empty"]:
            passed = not questions
        else:
            needle = str(sample["expect_question_contains"])
            passed = any(needle in question for question in questions)
        detail.update(status="passed" if passed else "failed", questions=questions)
        details.append(detail)
    return _task_result("mining", details)


async def evaluate_retrieval(
    samples: Sequence[Mapping[str, Any]],
    search: Callable[[str], Awaitable[Sequence[Mapping[str, Any]]]],
) -> dict[str, Any]:
    details = []
    for sample in samples:
        detail = {"id": sample["id"], "query": sample["query"],
                  "expect_answer_contains": sample["expect_answer_contains"]}
        try:
            hits = list(await search(sample["query"]))
        except Exception as exc:
            detail.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            details.append(detail)
            continue
        top = hits[0] if hits else None
        answer = top.get("answer") if isinstance(top, Mapping) else None
        passed = isinstance(answer, str) and sample["expect_answer_contains"] in answer
        detail.update(status="passed" if passed else "failed", hits=len(hits),
                      top_question=(top or {}).get("question") if isinstance(top, Mapping) else None,
                      top_answer=answer)
        details.append(detail)
    return _task_result("retrieval", details)


async def evaluate_tools(
    samples: Sequence[Mapping[str, Any]],
    run_turn: Callable[[str], Awaitable[Sequence[str]]],
) -> dict[str, Any]:
    details = []
    for sample in samples:
        detail = {"id": sample["id"], "message": sample["message"],
                  "expected_any": list(sample["expected_any"]),
                  "comparability": sample["comparability"]}
        if sample["comparability"] == "not_comparable":
            detail.update(status="not_comparable", reason=sample["reason"], observed=[])
            details.append(detail)
            continue
        try:
            names = list(dict.fromkeys(await run_turn(sample["message"])))
        except Exception as exc:
            detail.update(status="failed", error=f"{type(exc).__name__}: {exc}", observed=[])
            details.append(detail)
            continue
        expected = set(sample["expected_any"])
        passed = not names if not expected else bool(set(names) & expected)
        detail.update(status="passed" if passed else "failed", observed=names)
        details.append(detail)
    return _task_result("tools", details)


def _summary_checks(sample: Mapping[str, Any], summary: str, must_include: Sequence[str]) -> dict[str, Any]:
    errors: list[str] = []
    if not sample["min_length"] <= len(summary) <= sample["max_length"]:
        errors.append(f"长度 {len(summary)} 不在 {sample['min_length']}–{sample['max_length']} 字范围内")
    missing = [term for term in must_include if term not in summary]
    if missing:
        errors.append(f"缺少关键事实：{', '.join(missing)}")
    banned = [term for term in sample["must_not_include"] if term in summary]
    if banned:
        errors.append(f"保留寒暄：{', '.join(banned)}")
    if sample["check_digits_from_source"]:
        source = sample["previous"] + "\n" + sample["dialog"]
        allowed = set(NUMBER_PATTERN.findall(source))
        invented = sorted(set(NUMBER_PATTERN.findall(summary)) - allowed)
        if invented:
            errors.append(f"编造数字实体：{', '.join(invented)}")
    return {"passed": not errors, "errors": errors}


async def evaluate_summary(
    samples: Sequence[Mapping[str, Any]],
    summarize: Callable[[str, str], Awaitable[str]],
) -> dict[str, Any]:
    from app.services.summary import SummaryResult

    details = []
    for sample in samples:
        detail = {"id": sample["id"], "name": sample["name"],
                  "comparability": sample["comparability"]}
        try:
            raw = await summarize(sample["previous"], sample["dialog"])
            summary = SummaryResult.model_validate_json(raw).summary
        except Exception as exc:
            detail.update(status="failed" if sample["comparability"] == "comparable" else "not_comparable",
                          error=f"{type(exc).__name__}: {exc}", summary="")
            if sample["comparability"] == "not_comparable":
                detail["reason"] = sample["reason"]
                detail["extension_passed"] = False
            details.append(detail)
            continue
        if sample["comparability"] == "comparable":
            checks = _summary_checks(sample, summary, sample["must_include"])
            detail.update(status="passed" if checks["passed"] else "failed",
                          summary=summary, checks=checks["errors"])
        else:
            extension = _summary_checks(sample, summary, sample["extension_must_include"])
            detail.update(status="not_comparable", reason=sample["reason"], summary=summary,
                          extension_passed=extension["passed"], extension_errors=extension["errors"])
        details.append(detail)
    return _task_result("summary", details)


class _ScriptedModel:
    """假模型只按队列返回固定结构化结果或文本，用于离线演练。"""

    def __init__(self, *, structured: Sequence[Any] = (), texts: Sequence[Any] = ()) -> None:
        self._structured = list(structured)
        self._texts = list(texts)

    def with_structured_output(self, schema, *, method: str = "json_schema", **kwargs: Any):
        def run(_: Any) -> Any:
            if not self._structured:
                raise RuntimeError("假模型的结构化结果已用完")
            item = self._structured.pop(0)
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, schema):
                return item
            return schema.model_validate(item)

        return RunnableLambda(run)

    async def ainvoke(self, messages: Any) -> AIMessage:
        if not self._texts:
            raise RuntimeError("假模型的文本结果已用完")
        item = self._texts.pop(0)
        if isinstance(item, BaseException):
            raise item
        return AIMessage(content=str(item))


def _fake_extract_outputs(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    outputs = [
        {"order_id": "MH20260701123", "request_type": "仅退款", "expected_solution": "退款"},
        {"order_id": "MH20260705888", "request_type": "换货", "expected_solution": "换成三文鱼口味"},
        {"order_id": None, "request_type": "维修", "expected_solution": "维修自动喂食器"},
        {"order_id": None, "request_type": "投诉", "expected_solution": "投诉快递员"},
        {"order_id": None, "request_type": "其他", "expected_solution": "询问保养事项"},
    ]
    if len(samples) != len(outputs):
        raise ValueError("假模型抽取结果数量与样例不一致")
    return outputs


async def run_fake(bundle: Bundle, tasks: Sequence[str]) -> dict[str, Any]:
    from app.knowledge.mine import MinedBatch, MinedQA, QACategory, _extract_batch
    from app.services.extraction import extract_aftersales
    from app.services.summary import summary_messages

    settings = SimpleNamespace(structured_output_method="json_schema")
    results: dict[str, Any] = {}
    if "extract" in tasks:
        model = _ScriptedModel(structured=_fake_extract_outputs(bundle.extract))

        async def extract(text: str) -> Any:
            return await extract_aftersales(model, settings, text)

        results["extract"] = await evaluate_extract(bundle.extract, extract)
    if "mining" in tasks:
        model = _ScriptedModel(structured=[
            MinedBatch(items=[MinedQA(conversation_id="mining-01", question="运费怎么算啊",
                                      answer="单笔订单满99元包邮,未满收取10元运费,偏远地区另计。",
                                      category=QACategory.POSTAGE)]),
            MinedBatch(items=[]),
        ])

        async def mine(conversation_id: str, messages: list[dict[str, str]]) -> list[str]:
            items = await _extract_batch(model, settings,
                                         [("original_mining_samples.json", conversation_id, messages)])
            return [item.question for item in items]

        results["mining"] = await evaluate_mining(bundle.mining, mine)
    if "retrieval" in tasks:
        answers = {
            "邮费是多少": "单笔订单满 99 元包邮，未满收取 10 元运费。",
            "快递费怎么收": "运费按订单金额收取。",
            "多久能发货": "现货商品付款后 48 小时内发货。",
            "东西不想要了能退吗": "7 天内可申请退货。",
            "怎么开发票": "在订单页提交开票申请。",
        }

        async def search(query: str) -> list[dict[str, Any]]:
            return [{"question": query, "answer": answers[query], "score": 1.0}]

        results["retrieval"] = await evaluate_retrieval(bundle.retrieval, search)
    if "tools" in tasks:
        by_message = {sample["message"]: list(sample["expected_any"]) for sample in bundle.tools}

        async def run_turn(message: str) -> list[str]:
            return by_message[message]

        results["tools"] = await evaluate_tools(bundle.tools, run_turn)
    if "summary" in tasks:
        model = _ScriptedModel(texts=[
            json.dumps({"summary": "订单1001的猫爬架到货散架，顾客要求退款，手机13800138000，已备注派送前致电。"},
                       ensure_ascii=False),
            json.dumps({"summary": "订单2002的猫粮已签收3天，顾客因猫不爱吃要求退款，客服已记录退款诉求。"},
                       ensure_ascii=False),
            json.dumps({"summary": "订单1001的猫爬架补发立柱，3天内发出。"}, ensure_ascii=False),
        ])

        async def summarize(previous: str, dialog: str) -> str:
            rows = [SimpleNamespace(role=item["role"], content=item["content"], tool_calls=[])
                    for item in parse_dialog(dialog)]
            response = await model.ainvoke(summary_messages(previous, rows))
            return response.content if isinstance(response.content, str) else json.dumps(response.content, ensure_ascii=False)

        results["summary"] = await evaluate_summary(bundle.summary, summarize)
    return {"mode": "fake", "tasks": results}


async def _http_extract(base_url: str, text: str) -> Mapping[str, Any]:
    import httpx

    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(f"{base_url.rstrip('/')}/aftersales/extract", json={"text": text})
        if response.is_error:
            detail = response.json().get("detail") if response.headers.get("content-type", "").startswith("application/json") else response.text
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        data = response.json()
        if not isinstance(data, Mapping):
            raise RuntimeError("抽取接口返回的不是对象")
        return data


async def _tool_names_from_lines(lines: Any) -> list[str]:
    names: list[str] = []
    event = ""
    data: list[str] = []

    def consume() -> None:
        nonlocal event, data
        if event == "tool_start" and data:
            try:
                payload = json.loads("\n".join(data))
            except json.JSONDecodeError:
                payload = {}
            name = payload.get("name") if isinstance(payload, dict) else None
            if isinstance(name, str) and name and name not in names:
                names.append(name)
        elif event == "error" and data:
            try:
                payload = json.loads("\n".join(data))
            except json.JSONDecodeError:
                payload = {}
            message = payload.get("message") if isinstance(payload, dict) else None
            raise RuntimeError(str(message or "聊天流返回 error 事件"))
        event, data = "", []

    async for line in lines:
        if line == "":
            consume()
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    consume()
    return names


async def _live_tools(base_url: str, samples: Sequence[Mapping[str, Any]], timeout: float) -> dict[str, Any]:
    import httpx

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            health = await client.get(f"{base_url.rstrip('/')}/health")
        except Exception as exc:
            raise RuntimeError(f"无法连接应用 {base_url}：{type(exc).__name__}") from None
        try:
            health.raise_for_status()
        except Exception:
            raise RuntimeError(f"应用健康检查失败：HTTP {health.status_code}") from None
        try:
            health_body = health.json()
        except ValueError:
            raise RuntimeError("应用健康检查返回的不是 JSON") from None
        if not isinstance(health_body, Mapping) or health_body.get("status") != "ok":
            raise RuntimeError("应用健康检查未返回 status=ok")

        async def run_turn(message: str) -> list[str]:
            session_id = f"aux-eval-{uuid4().hex}"
            async with client.stream("POST", f"{base_url.rstrip('/')}/chat/stream",
                                     json={"message": message, "session_id": session_id}) as response:
                response.raise_for_status()
                return await _tool_names_from_lines(response.aiter_lines())

        return await evaluate_tools(samples, run_turn)


async def run_live(bundle: Bundle, tasks: Sequence[str], base_url: str, timeout: float) -> dict[str, Any]:
    from app.config import load_settings

    settings = load_settings() if set(tasks) & {"mining", "retrieval", "summary"} else None
    results: dict[str, Any] = {}
    if "extract" in tasks:
        results["extract"] = await evaluate_extract(
            bundle.extract, lambda text: _http_extract(base_url, text)
        )
    if "mining" in tasks:
        from app.knowledge.mine import _extract_batch
        from app.model import build_chat_model

        assert settings is not None
        model = build_chat_model(settings)

        async def mine(conversation_id: str, messages: list[dict[str, str]]) -> list[str]:
            items = await _extract_batch(model, settings,
                                         [("original_mining_samples.json", conversation_id, messages)])
            return [item.question for item in items]

        results["mining"] = await evaluate_mining(bundle.mining, mine)
    if "retrieval" in tasks:
        from app.db.database import Database
        from app.knowledge.retrieval import KnowledgeBase
        from app.knowledge.vector_store import MilvusVectorStore
        from app.model import build_embedding_model

        assert settings is not None
        database = Database(settings.database_url)
        knowledge = KnowledgeBase(
            database,
            MilvusVectorStore(settings.milvus_uri, settings.milvus_collection, hybrid=True,
                              embedding_text_format=settings.embedding_text_format),
            build_embedding_model(settings),
            top_k=settings.retrieval_top_k,
            min_score=settings.retrieval_min_score,
            strategy="dense",
        )
        try:
            async def search(query: str) -> list[dict[str, Any]]:
                return await asyncio.to_thread(knowledge.search_with_scores, query, strategy="dense")

            results["retrieval"] = await evaluate_retrieval(bundle.retrieval, search)
        finally:
            database.engine.dispose()
    if "tools" in tasks:
        results["tools"] = await _live_tools(base_url, bundle.tools, timeout)
    if "summary" in tasks:
        from app.model import build_summary_model
        from app.services.summary import summary_messages

        assert settings is not None
        model = build_summary_model(settings)

        async def summarize(previous: str, dialog: str) -> str:
            rows = [SimpleNamespace(role=item["role"], content=item["content"], tool_calls=[])
                    for item in parse_dialog(dialog)]
            response = await model.ainvoke(summary_messages(previous, rows))
            return response.content if isinstance(response.content, str) else json.dumps(response.content, ensure_ascii=False)

        results["summary"] = await evaluate_summary(bundle.summary, summarize)
    return {"mode": "live", "tasks": results}


def _render(payload: Mapping[str, Any]) -> str:
    mode = payload["mode"]
    lines = [f"模式：{'数据检查' if mode == 'data_check' else '离线假模型演练' if mode == 'fake' else '真实模型/服务'}"]
    if mode == "data_check":
        for task in TASKS:
            result = payload["tasks"].get(task)
            if result is None:
                continue
            extra = (f"，可比 {result['comparable']}，不可比 {result['not_comparable']}"
                     if "comparable" in result else "")
            lines.append(f"{task}：{result['total']} 题{extra}")
        lines.append(f"口径限制：{len(payload['limitations'])} 条")
        for item in payload["limitations"]:
            lines.append(f"  [{item['sample']}] {item['detail']}")
        return "\n".join(lines)
    for task in TASKS:
        result = payload["tasks"].get(task)
        if result is None:
            continue
        if result.get("not_comparable"):
            lines.append(f"{task}：可比 {result['total'] - result['not_comparable']} 题，"
                         f"通过 {result['passed']}/{result['total'] - result['not_comparable']}，"
                         f"不可比 {result['not_comparable']}，失败 {result['failed']}")
        else:
            lines.append(f"{task}：通过 {result['passed']}/{result['total']}，部分通过 {result['partial']}，"
                         f"不可比 {result['not_comparable']}，失败 {result['failed']}")
        for item in result["details"]:
            if item["status"] == "failed" or item.get("extension_passed") is False:
                reason = (item.get("error")
                          or "；".join(item.get("extension_errors") or item.get("checks") or [])
                          or (f"实际工具：{', '.join(item.get('observed') or ['未调用'])}" if item.get("observed") is not None else "")
                          or (f"首条答案：{item.get('top_answer')}" if item.get("top_answer") is not None else ""))
                lines.append(f"  [{item['id']}] {reason}")
    if mode == "fake":
        lines.append("假模型结果只验证流程，不代表真实模型效果。")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("data", "fake", "live"), default="data",
                        help="data 只检查样例；fake 用假模型演练；live 调用真实模型/服务")
    parser.add_argument("--tasks", nargs="+", choices=("all", *TASKS),
                        help="live 必填；data/fake 省略时跑全部")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000",
                        help="live 的抽取和工具请求地址")
    parser.add_argument("--timeout", type=float, default=180, help="live 工具请求超时秒数")
    parser.add_argument("--output", type=Path, help="保存新报告，不覆盖已有文件")
    parser.add_argument("--json", action="store_true", help="打印完整 JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("报告已存在，请使用新的输出路径")
    if args.mode == "live" and not args.tasks:
        parser.error("live 必须用 --tasks 明确指定评估项")
    selected = list(args.tasks or TASKS)
    if "all" in selected:
        if len(selected) > 1:
            parser.error("all 不能和其他评估项同时使用")
        selected = list(TASKS)
    selected = list(dict.fromkeys(selected))
    try:
        bundle = load_bundle(args.dataset_dir)
        if args.mode == "data":
            payload = data_check(bundle, selected)
        elif args.mode == "fake":
            payload = asyncio.run(run_fake(bundle, selected))
        else:
            payload = asyncio.run(run_live(bundle, selected, args.base_url, args.timeout))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
        return 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else _render(payload))
    failed = sum(result.get("failed", 0) for result in payload.get("tasks", {}).values())
    return 1 if args.mode != "data" and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
