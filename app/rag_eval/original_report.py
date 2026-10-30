"""原项目口径评估的 JSON 与 Markdown 报告。"""
from __future__ import annotations

from .original_caliber import (
    ABSENT_BUCKET, BUCKET_LABELS, GRADED_BUCKETS, STRATEGIES, STRATEGY_LABELS,
)
from .original_usage import summarize_usage
from .report import case_retrieval


def _cell(rows: list[dict], strategy: str, bucket: str, getter) -> dict:
    values = []
    for row in rows:
        if row.get("strategy") != strategy:
            continue
        if bucket != "overall" and row.get("bucket") != bucket:
            continue
        value = getter(row)
        if value is not None:
            values.append(value)
    return {"value": round(sum(values) / len(values), 3) if values else None,
            "n": len(values)}


def _retrieval_rows(retrievals: list[dict], cases: list[dict]) -> list[dict]:
    by_id = {case["id"]: case for case in cases}
    rows = []
    for item in retrievals:
        case = by_id.get(item.get("id"))
        if not case or case["bucket"] not in GRADED_BUCKETS:
            continue
        if item.get("status", "completed") != "completed":
            continue
        metrics = case_retrieval(case, item.get("hits") or [])
        rows.append({"id": case["id"], "bucket": case["bucket"],
                     "strategy": item.get("strategy"), "metrics": metrics})
    return rows


def _summary(rows: list[dict], getter) -> dict:
    return {
        strategy: {
            bucket: _cell(rows, strategy, bucket, getter)
            for bucket in (*GRADED_BUCKETS, "overall")
        }
        for strategy in STRATEGIES
    }


def build(run: dict, retrievals: list[dict], results: list[dict], cases: list[dict]) -> dict:
    """汇总已完成样本；失败和未完成样本不进入分母，也不写成 0。"""
    by_id = {case["id"]: case for case in cases}
    retrieval_rows = _retrieval_rows(retrievals, cases)
    generation_rows = [
        row for row in results
        if row.get("strategy") in STRATEGIES
        and row.get("status") == "completed"
        and by_id.get(row.get("id"), {}).get("bucket") in GRADED_BUCKETS
    ]
    faithfulness_rows = [row for row in generation_rows if row.get("strategy") == "hybrid_rerank"]

    retrieval = {
        metric: _summary(retrieval_rows, lambda row, key=metric: row["metrics"].get(key))
        for metric in ("recall@5", "mrr", "evidence")
    }
    answer_coverage = _summary(
        generation_rows, lambda row: row.get("metrics", {}).get("answer_coverage")
    )
    faithfulness = {
        bucket: _cell(faithfulness_rows, "hybrid_rerank", bucket,
                      lambda row: row.get("metrics", {}).get("faithfulness"))
        for bucket in (*GRADED_BUCKETS, "overall")
    }

    refusal_rows = [row for row in results if row.get("strategy") == "online_refusal"]
    refusal_done = [row for row in refusal_rows if row.get("status") == "completed"
                    and row.get("refused") is not None]
    correct = sum(bool(row.get("refused")) for row in refusal_done)
    refusal = {
        "mode": "production_knowledge_exit_graph",
        "value": round(correct / len(refusal_done), 3) if refusal_done else None,
        "correct": correct,
        "total": len(refusal_done),
        "expected": run.get("refusal_expected", run.get("refusal_total", 0)),
        "skipped": bool(run.get("skip_generation")),
        "cases": [
            {"id": row.get("id"), "query": row.get("query"),
             "final_answer": row.get("final_answer"), "stop_reason": row.get("stop_reason"),
             "gate": row.get("gate"), "sources": row.get("sources") or []}
            for row in refusal_done if row.get("refused") is False
        ],
        "skipped_ids": [row.get("id") for row in refusal_rows if row.get("status") == "failed"],
        "rows": [
            {"id": row.get("id"), "status": row.get("status"), "refused": row.get("refused"),
             "reason": row.get("reason"), "stop_reason": row.get("stop_reason"),
             "final_answer": row.get("final_answer"), "stage": row.get("stage"),
             "error": row.get("error"), "gate": row.get("gate"),
             "retrieval": row.get("retrieval"), "diagnostics": row.get("diagnostics"),
             "candidates": row.get("candidates") or [], "sources": row.get("sources") or [],
             "usage": row.get("usage"), "duration_seconds": row.get("duration_seconds")}
            for row in refusal_rows
        ],
    }

    guard_hits = [hit for row in results for hit in (row.get("guard_hits") or [])]
    guard = {
        "hits": len(guard_hits),
        "fixed": sum(bool(hit.get("fixed")) for hit in guard_hits),
        "cases": sorted(guard_hits, key=lambda hit: (hit.get("id", ""), hit.get("strategy", ""))),
    }

    retrieval_failed = [
        {"id": row.get("id"), "strategy": row.get("strategy"), "error": row.get("error")}
        for row in retrievals if row.get("status") == "failed"
    ]
    generation_failed = [
        {"id": row.get("id"), "strategy": row.get("strategy"),
         "stage": row.get("stage"), "error": row.get("error"),
         "usage": row.get("usage"), "duration_seconds": row.get("duration_seconds")}
        for row in results
        if row.get("strategy") in STRATEGIES and row.get("status") == "failed"
    ]
    refusal_failed = [
        {"id": row.get("id"), "stage": row.get("stage"), "error": row.get("error"),
         "gate": row.get("gate"), "usage": row.get("usage"),
         "duration_seconds": row.get("duration_seconds")}
        for row in refusal_rows if row.get("status") == "failed"
    ]

    generation_all = [row for row in results if row.get("strategy") in STRATEGIES]
    total_usage = summarize_usage(results)
    refusal_usage = summarize_usage(refusal_rows)
    refusal_usage["note"] = "token 取隔离知识出口图最终状态；未回传用量的自检子调用不在其中。"
    usage = {
        "generation": summarize_usage(generation_all),
        "refusal": refusal_usage,
        "total": total_usage,
        "retrieval": {
            "tracked": False, "cost_status": "unknown",
            "note": "检索实现未回传嵌入或重排模型调用用量；token 和费用未知。",
            "duration_seconds": run.get("retrieval_seconds"),
        },
        "runtime": {
            "current_execution_seconds": run.get("execution_seconds"),
            "total_execution_seconds": run.get("total_execution_seconds"),
            "retrieval_seconds": run.get("retrieval_seconds"),
            "generation_seconds": run.get("generation_seconds"),
            "sample_duration_seconds": total_usage["row_duration_seconds"],
        },
    }

    config = run.get("snapshot", {}).get("config", {})
    return {
        "meta": {
            "run_id": run["id"], "status": run.get("status"),
            "mode": run.get("mode"), "dataset_version": run.get("dataset_version"),
            "knowledge_version": run.get("knowledge_version"),
            "model": config.get("llm_model"), "judge_temperature": 0,
            "concurrency": config.get("rag_eval_concurrency"),
            "gate_config": {
                "evidence_confidence_threshold": config.get("evidence_confidence_threshold"),
                "evidence_selfcheck": config.get("evidence_selfcheck"),
                "retrieval_strategy": config.get("retrieval_strategy"),
            },
            "skip_generation": bool(run.get("skip_generation")),
            "created_at": run.get("created_at"),
            "generated_at": run.get("updated_at"),
        },
        "counts": {
            "cases": len(cases),
            "retrieval_total": run.get("total", 0),
            "retrieval_completed": sum(row.get("status", "completed") == "completed" for row in retrievals),
            "retrieval_failed": len(retrieval_failed),
            "generation_total": run.get("generation_total", 0),
            "generation_completed": run.get("generation_completed", 0),
            "generation_failed": len(generation_failed),
            "refusal_completed": run.get("refusal_completed", 0),
            "refusal_failed": len(refusal_failed),
        },
        "retrieval": retrieval,
        "answer_coverage": answer_coverage,
        "faithfulness": faithfulness,
        "refusal": refusal,
        "guard": guard,
        "usage": usage,
        "failures": {"retrieval": retrieval_failed, "generation": generation_failed,
                      "refusal": refusal_failed},
        "unaligned": [
            *(["A27 保留原项目的滤芯与包邮要点；当前知识规定 2000 积分可兑换上门服务，兑换实物单独配送需支付基础运费。"] if "A27" in by_id else []),
            *(["A28 保留原项目的 6 元运费要点；当前知识规定该场景收取 10 元基础运费。"] if "A28" in by_id else []),
            "检索使用当前项目的 KnowledgeBase、查询理解、嵌入和重排实现；只有章节词包含匹配、章节组部分分和证据要点机械匹配沿用原项目。",
            "四策略生成沿用原项目提示词文本，但模型、结构化输出封装、并发和超时由当前项目控制；裁判温度固定为 0。",
            "D 桶在隔离知识出口图中运行生产 force_knowledge_retrieval、knowledge_evidence_gate、agent 和 fallback 节点；不是独立评估生成器，也不是完整聊天图，未运行指代、意图和审计。",
            "D 桶工具注册按生产构造；若 Agent 调用 MCP 工具，外部服务不在隔离数据库内，工具结果和低置信度记录写隔离评估库。",
            "D 桶只有证据闸拒绝才算正确拒答；证据闸放行但 Agent 失败、自检异常或检索异常记 failed，不借用兜底文本冒充正确拒答。",
            "不运行原项目读图小注、编造台账，也不覆盖 data/ch04 报告；运行列表和存储与当前 /rag-eval 相互独立。",
        ],
    }


def _fmt(cell: dict) -> str:
    if cell.get("value") is None:
        return "—"
    return f"{cell['value']:.3f}（n={cell['n']}）"


def _metric_table(title: str, data: dict, note: str = "") -> list[str]:
    lines = [f"## {title}", ""]
    if note:
        lines.extend([note, ""])
    lines.append("| 分桶 | " + " | ".join(STRATEGY_LABELS[strategy] for strategy in STRATEGIES) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in STRATEGIES) + " |")
    for bucket in (*GRADED_BUCKETS, "overall"):
        cells = [_fmt(data[strategy][bucket]) for strategy in STRATEGIES]
        lines.append(f"| {BUCKET_LABELS[bucket]} | " + " | ".join(cells) + " |")
    return lines


def _token_text(summary: dict) -> str:
    calls = summary.get("calls", 0)
    if not calls:
        return "token 未知（没有记录到模型调用）"
    total = summary.get("total_tokens")
    status = summary.get("tokens_status")
    if status == "unknown" or total is None:
        return f"token 未知（{calls} 次调用未返回完整用量）"
    if status == "partial":
        if summary.get("tokens_unknown_calls"):
            return (f"token {total}（部分捕获；仅 {summary['tokens_known_calls']}/{calls} 次调用返回，"
                    "其余未知）")
        return f"token {total}（部分捕获；未覆盖的调用记为未知）"
    unknown = summary.get("tokens_unknown_calls", 0)
    if unknown:
        return f"token {total}（仅 {summary['tokens_known_calls']}/{calls} 次调用返回，其余未知）"
    return f"token {total}（{calls} 次调用）"


def _cost_text(summary: dict) -> str:
    if not summary.get("calls"):
        return "费用未知（没有记录到模型调用）"
    status = summary.get("cost_status")
    if status == "known":
        currency = summary.get("currency") or ""
        return f"费用 {summary['cost']:.6f} {currency}".rstrip()
    if status == "partial":
        return f"费用未知（仅 {summary['cost_known_calls']}/{summary['calls']} 次调用返回费用）"
    if status == "mixed_currency":
        return "费用未知（调用返回了多种币种，未换算）"
    return "费用未知（服务未返回费用）"


def _duration_text(value) -> str:
    return "未记录" if value is None else f"{float(value):.3f} 秒"


def markdown(report: dict) -> str:
    meta, counts = report["meta"], report["counts"]
    lines = [
        "# 原项目口径 RAG 评估", "",
        f"运行 `{meta['run_id']}` · 状态 {meta['status']} · 数据集 {meta['dataset_version']} · "
        f"知识版本 {meta['knowledge_version']}", "",
        f"检索完成 {counts['retrieval_completed']}/{counts['retrieval_total']}，失败 {counts['retrieval_failed']}；"
        f"生成完成 {counts['generation_completed']}/{counts['generation_total']}，失败 {counts['generation_failed']}；"
        f"D 桶拒答完成 {counts['refusal_completed']}，失败 {counts['refusal_failed']}。", "",
        "失败和未完成样本不进入分母，不按 0 分计入。", "",
    ]
    lines.extend(_metric_table("检索 Recall@5", report["retrieval"]["recall@5"],
                               "Top-5 覆盖的必需章节组比例；跨文档题按章节组给部分分。"))
    lines.extend([""])
    lines.extend(_metric_table("检索 MRR", report["retrieval"]["mrr"],
                               "必需章节在 Top-10 中最早名次的倒数，再按章节组平均。"))
    lines.extend([""])
    lines.extend(_metric_table("证据覆盖", report["retrieval"]["evidence"],
                               "Top-10 召回问法:答案中出现的标准要点比例，机械匹配，不调用模型。"))
    lines.extend([""])
    lines.extend(_metric_table("四策略答案覆盖度", report["answer_coverage"],
                               "生成答案正确覆盖的要点数除以标准要点总数；遗漏、编造或答错不算。"))
    lines.extend(["", "## 混合重排忠实度", "",
                  "只评混合 + 重排；忠实度取裁判布尔值的平均值，拒答和无事实答案不参与。", "",
                  "| 分桶 | 忠实度 |", "| --- | ---: |"])
    for bucket in (*GRADED_BUCKETS, "overall"):
        lines.append(f"| {BUCKET_LABELS[bucket]} | {_fmt(report['faithfulness'][bucket])} |")
    refusal = report["refusal"]
    refusal_rate = "—" if refusal["value"] is None else f"{refusal['value']:.3f}"
    lines.extend(["", "## D 桶线上拒答（隔离知识出口图）", "",
                  f"正确拒答 {refusal['correct']}/{refusal['total']}，"
                  f"通过率 {refusal_rate}；"
                  f"计划 {refusal['expected']} 题。"])
    if refusal["skipped"]:
        lines.append("生成段已跳过，D 桶本轮未评，不按 0 分计入。")
    if refusal["cases"]:
        lines.append("")
        lines.append("该拒没拒：")
        for case in refusal["cases"]:
            answer = (case.get("final_answer") or "").replace("\n", " ")[:160]
            lines.append(f"- {case['id']}「{case['query']}」← {answer or case.get('stop_reason')}")
    if refusal["skipped_ids"]:
        lines.append("-")
        lines.append("未评上：" + "、".join(str(item) for item in refusal["skipped_ids"]))
    guard = report["guard"]
    lines.extend(["", "## 型号护栏", "",
                  f"命中 {guard['hits']} 次，重写救回 {guard['fixed']} 次。"])
    for hit in guard["cases"]:
        lines.append(f"- {hit['id']}（{hit['strategy']}）证据外型号：{'、'.join(hit['models'])}；"
                     f"{'重写后干净' if hit['fixed'] else '重写后仍不干净'}")
    lines.extend(["", "## 失败与跳过", ""])
    failures = report["failures"]
    lines.append(f"- 检索失败：{len(failures['retrieval'])} 个组合。")
    lines.append(f"- 生成失败：{len(failures['generation'])} 个组合；这些组合不计分，续跑会补。")
    lines.append(f"- D 桶失败：{len(failures['refusal'])} 题。")
    for row in failures["generation"]:
        if (row.get("usage") or {}).get("calls") or row.get("duration_seconds") is not None:
            lines.append(
                f"- 生成失败 {row.get('id')}（{row.get('strategy')}，{row.get('stage')}）："
                f"耗时 {_duration_text(row.get('duration_seconds'))}，"
                f"{_token_text(summarize_usage([row]))}，{_cost_text(summarize_usage([row]))}。"
            )
    for row in failures["refusal"]:
        if (row.get("usage") or {}).get("calls") or row.get("duration_seconds") is not None:
            lines.append(
                f"- D 桶失败 {row.get('id')}（{row.get('stage')}）："
                f"耗时 {_duration_text(row.get('duration_seconds'))}，"
                f"{_token_text(summarize_usage([row]))}，{_cost_text(summarize_usage([row]))}。"
            )
    usage = report["usage"]
    runtime = usage["runtime"]
    lines.extend(["", "## 用量、费用与耗时", "",
                  "只记录服务实际返回的 token 和费用；缺失记未知，不按价格表推算。续跑保留已完成调用的记录。", "",
                  f"- 生成段：{_token_text(usage['generation'])}；{_cost_text(usage['generation'])}；"
                  f"样本累计耗时 {_duration_text(usage['generation']['row_duration_seconds'])}。",
                  f"- D 桶：{_token_text(usage['refusal'])}；{_cost_text(usage['refusal'])}；"
                  f"样本累计耗时 {_duration_text(usage['refusal']['row_duration_seconds'])}。"
                  f"{usage['refusal']['note']}",
                  f"- 生成与拒答合计：{_token_text(usage['total'])}；{_cost_text(usage['total'])}。",
                  f"- 检索段：{usage['retrieval']['note']}耗时 {_duration_text(usage['retrieval']['duration_seconds'])}。",
                  f"- 本次执行：{_duration_text(runtime['current_execution_seconds'])}；"
                  f"历次执行累计：{_duration_text(runtime['total_execution_seconds'])}。",
                  f"- 生成段本次运行：{_duration_text(runtime['generation_seconds'])}；"
                  f"全部生成与拒答样本耗时合计：{_duration_text(runtime['sample_duration_seconds'])}。"])
    lines.extend(["", "## 与原项目的差异", ""])
    lines.extend(f"- {item}" for item in report["unaligned"])
    lines.extend(["", "## 运行信息", "",
                  f"- 生成模型：{meta['model']}；裁判温度：{meta['judge_temperature']}。",
                  f"- 知识出口：策略 {meta['gate_config']['retrieval_strategy']}；"
                  f"组合阈值 {meta['gate_config']['evidence_confidence_threshold']}；"
                  f"生成前自检 {'开' if meta['gate_config']['evidence_selfcheck'] else '关'}。",
                  f"- 并发：{meta['concurrency']}；生成段跳过：{'是' if meta['skip_generation'] else '否'}。",
                  f"- 创建时间：{meta.get('created_at') or '未知'}；"
                  f"最新更新时间：{meta['generated_at']}。"])
    return "\n".join(lines) + "\n"
