"""原项目口径 RAG 评估：四策略覆盖、混合重排忠实度、D 桶隔离知识出口图拒答。

默认只校验题集并打印计划，不调用真实模型、嵌入或重排。真实运行必须显式加
``--live`` 并事先取得模型调用授权。产物写入独立的 ``rag-eval-original`` 目录，
不覆盖当前 ``/rag-eval`` 的运行和历史报告。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.rag_eval.original_caliber import ABSENT_BUCKET, BUCKET_LABELS, GRADED_BUCKETS
from app.rag_eval.original_data import ORIGINAL_DATASET, bucket_counts, load_cases, select_cases


def _plan(cases: list[dict], skip_gen: bool, dataset: Path) -> dict:
    graded = [case for case in cases if case["bucket"] in GRADED_BUCKETS]
    absent = [case for case in cases if case["bucket"] == ABSENT_BUCKET]
    return {
        "dataset": str(dataset),
        "cases": len(cases),
        "buckets": bucket_counts(cases),
        "retrieval_total": len(graded) * 4,
        "generation_total": 0 if skip_gen else len(graded) * 4,
        "refusal_total": len(absent),
        "skip_generation": skip_gen,
        "case_ids": [case["id"] for case in cases],
    }


def _print_plan(plan: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    buckets = plan["buckets"]
    bucket_text = "、".join(f"{BUCKET_LABELS[key]} {buckets.get(key, 0)}"
                              for key in (*GRADED_BUCKETS, ABSENT_BUCKET))
    print(f"题集：{plan['dataset']}")
    print(f"题目：{plan['cases']}（{bucket_text}）")
    print(f"检索组合：{plan['retrieval_total']}；生成：{plan['generation_total']}；"
          f"D 桶拒答：{plan['refusal_total']}")
    if len(plan["case_ids"]) <= 20:
        print("题号：" + "、".join(plan["case_ids"]))
    print("模式：数据检查（未调用模型）。加 --live 运行真实检索与生成。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ORIGINAL_DATASET,
                        help="原项目题集；默认 evaluations/original/eval_ch04.jsonl")
    parser.add_argument("--ids", nargs="+", help="小样本题号，例如 A1 B1 C1")
    parser.add_argument("--buckets", nargs="+", help="只跑指定分桶")
    parser.add_argument("--limit", type=int, help="只取筛选后的前 N 题")
    parser.add_argument("--skip-gen", action="store_true", help="只跑检索和证据覆盖，不调用生成/裁判/拒答模型")
    parser.add_argument("--resume", metavar="RUN_ID", help="继续指定运行，复用已完成组合")
    parser.add_argument("--output-dir", type=Path, help="独立存储目录；默认放在 RAG_EVAL_DIR 旁边")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出计划或最终运行信息")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只校验题集和打印计划，不调用模型")
    mode.add_argument("--live", action="store_true", help="调用真实检索、生成和裁判；需事先授权")
    args = parser.parse_args(argv)

    if args.resume and not args.live:
        parser.error("--resume 只能和 --live 一起使用")
    if args.resume and any((args.ids, args.buckets, args.limit is not None, args.skip_gen)):
        parser.error("--resume 不能同时指定题号、分桶、数量或 --skip-gen")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")

    try:
        cases = select_cases(load_cases(args.dataset), ids=args.ids,
                             buckets=args.buckets, limit=args.limit)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    plan = _plan(cases, args.skip_gen, args.dataset)
    if not args.live:
        _print_plan(plan, args.json)
        return 0

    from app.config import load_settings
    from app.db.database import Database
    from app.rag_eval.original_manager import OriginalEvaluationManager, original_root

    settings = load_settings()
    root = args.output_dir or original_root(settings)
    manager = OriginalEvaluationManager(settings, Database(settings.database_url), root)
    run = (manager.resume(args.resume) if args.resume else
           manager.create(ids=args.ids, buckets=args.buckets, limit=args.limit,
                          skip_gen=args.skip_gen))
    print(f"运行 {run['id']}；存储 {manager.storage.root}；"
          f"报告 {manager.storage.root / run['id'] / 'report.md'}", flush=True)

    last = None
    try:
        while True:
            current = manager.storage.get_run(run["id"])
            state = (current["status"], current.get("completed", 0), current.get("failed", 0),
                     current.get("generation_completed", 0), current.get("generation_failed", 0),
                     current.get("refusal_completed", 0), current.get("message"))
            if state != last:
                print(state, flush=True)
                last = state
            if current["status"] not in {"queued", "running"}:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        manager.stop(run["id"])
        print("已请求停止；等待当前调用保存。", flush=True)
        while manager.storage.get_run(run["id"])["status"] in {"queued", "running"}:
            time.sleep(1)

    final = manager.storage.get_run(run["id"])
    if args.json:
        print(json.dumps(manager.public(final), ensure_ascii=False, indent=2))
    else:
        print(f"状态：{final['status']}；失败：{final.get('failed', 0)}", flush=True)
        print(f"报告：{manager.storage.root / final['id'] / 'report.md'}", flush=True)
    ok = final["status"] in {"completed", "paused"} and final.get("failed", 0) == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
