"""使用原项目题目评估指代消解、查询扩写和多轮意图漂移。"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, cast

from app.agent.workflow import WorkflowNodes
from app.knowledge.understanding import QueryExpansion
from scripts.evaluate_intents import IntentSample, _FixedSequenceModel, _workflow, state_for_sample


DATASET = Path("evaluations/original/query-cases.json")
TASKS = ("coreference", "expansion", "drift")


def load_cases(path: Path = DATASET) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != set(TASKS):
        raise ValueError("题集必须包含指代、扩写和意图漂移")
    ids = set()
    for task in TASKS:
        if not isinstance(data[task], list) or not data[task]:
            raise ValueError(f"{task} 题集为空")
        for case in data[task]:
            if not isinstance(case.get("id"), str) or not case["id"] or case["id"] in ids:
                raise ValueError("题号为空或重复")
            ids.add(case["id"])
            if not isinstance(case.get("query"), str) or not case["query"]:
                raise ValueError("题目为空")
            history = case.get("history", [])
            if not isinstance(history, list) or any(not isinstance(x, dict) or x.get("role") not in {"user", "assistant"}
                                                    or not isinstance(x.get("content"), str) for x in history):
                raise ValueError("历史对话格式无效")
            if task == "coreference" and case.get("expected") not in {"rewrite", "passthrough"}:
                raise ValueError("指代题的预期无效")
            if task == "drift" and case.get("expected") != "物流":
                raise ValueError("意图漂移题的预期无效")
    return data


async def evaluate(cases: dict[str, list[dict]], workflow: WorkflowNodes, task: str) -> dict:
    results = {}
    for kind in (TASKS if task == "all" else (task,)):
        details = []
        for case in cases[kind]:
            sample = IntentSample(id=case["id"], text=case["query"], label=case.get("expected", "其他"),
                                  history=tuple(case.get("history", [])))
            state = state_for_sample(sample)
            try:
                if kind == "coreference":
                    update = await workflow.resolve_coreference(state)
                    trace = update.get("trace") or {}
                    if trace.get("coreference_status") != "resolved":
                        raise RuntimeError(trace.get("coreference_error") or "指代消解失败")
                    output = update["resolved_query"]
                    passed = (output != case["query"]) if case["expected"] == "rewrite" else (output == case["query"])
                elif kind == "expansion":
                    raw = await asyncio.wait_for(workflow.understanding.expand_queries(case["query"], None),
                                                 timeout=workflow.retrieval_timeout_seconds)
                    output = QueryExpansion.model_validate(raw.get("parsed")).queries
                    passed = len(output) == 3
                else:
                    update = await workflow.classify_intent(state)
                    trace = update.get("trace") or {}
                    if trace.get("intent_status") != "classified":
                        raise RuntimeError(trace.get("intent_error") or "意图分类失败")
                    output = update["intent"]
                    passed = output == case["expected"]
                details.append({"id": case["id"], "query": case["query"], "expected": case.get("expected"),
                                "output": output, "passed": passed, "error": None})
            except Exception as exc:
                details.append({"id": case["id"], "query": case["query"], "expected": case.get("expected"),
                                "output": None, "passed": False, "error": type(exc).__name__})
        results[kind] = {"total": len(details), "passed": sum(d["passed"] for d in details), "details": details}
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只用假模型演练")
    mode.add_argument("--live", action="store_true", help="调用真实模型，需事先授权")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path, help="保存新报告，不覆盖已有文件")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("报告已存在，请使用新的输出路径")
    cases = load_cases(args.dataset)
    selected = TASKS if args.task == "all" else (args.task,)
    payload: dict[str, Any] = {"dataset": str(args.dataset), "task": args.task,
                               "mode": "数据检查", "counts": {kind: len(cases[kind]) for kind in selected}}
    if args.live or args.dry_run:
        if args.dry_run:
            workflow = _workflow(_FixedSequenceModel())
            payload["mode"] = "离线假模型演练"
        else:
            from app.config import load_settings
            from app.model import build_chat_model, build_coreference_model, build_intent_model
            settings = load_settings()
            model = build_chat_model(settings)
            workflow = WorkflowNodes(model=model, settings=settings, coreference_model=build_coreference_model(settings),
                                     intent_model=build_intent_model(settings, model),
                                     knowledge=cast(Any, None), database=cast(Any, None),
                                     structured_output_method=settings.structured_output_method,
                                     retrieval_timeout_seconds=settings.retrieval_timeout_seconds)
            payload["mode"] = "真实模型"
        payload["results"] = asyncio.run(evaluate(cases, workflow, args.task))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"模式：{payload['mode']}；题集：{args.dataset}")
        for kind in selected:
            result = payload.get("results", {}).get(kind)
            print(f"{kind}：{result['passed']}/{result['total']} 通过" if result else f"{kind}：{len(cases[kind])} 题")
            if result:
                for item in result["details"]:
                    print(f"  {item['id']}：{item['query']} → {item['output']}；{'通过' if item['passed'] else '未通过'}" +
                          (f"（{item['error']}）" if item['error'] else ""))
        if args.dry_run:
            print("假模型结果只用于检查流程，不代表真实模型效果。")
    return 1 if args.live and any(item["error"] for group in payload["results"].values() for item in group["details"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
