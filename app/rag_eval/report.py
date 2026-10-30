"""四策略检索报告：章节排序与证据覆盖使用机械口径。"""
from __future__ import annotations

import re
import unicodedata
from statistics import mean

STRATEGIES = ("dense", "bm25", "hybrid", "hybrid_rerank")
LABELS = {"dense": "纯向量", "bm25": "纯 BM25", "hybrid": "混合 RRF", "hybrid_rerank": "混合 + 重排"}
BUCKETS = (
    ("A_policy", "政策类"),
    ("B_model", "型号类"),
    ("C_colloquial", "口语类"),
    ("E_multi", "跨文档类"),
)
ABSENT = "D_absent"
PUNCTUATION = re.compile(r"[，。、；：！？,.;:!?\"'“”‘’「」『』（）()\[\]【】《》<>·—–…~～]")


def normalize(text: str) -> str:
    """统一空格、全半角和标点，只留有意义的字符。"""
    value = unicodedata.normalize("NFKC", text or "").lower()
    return PUNCTUATION.sub("", re.sub(r"\s+", "", value))


def point_covered(point: dict, text: str) -> bool:
    haystack = normalize(text)
    for variant in (point.get("text", ""), *point.get("alternatives", [])):
        needle = normalize(variant)
        if len(needle) >= 2 and needle in haystack:
            return True
    return False


def case_retrieval(case: dict, hits: list[dict]) -> dict:
    """单题的检索口径：章节组决定 MRR 与 Recall，要点原文决定证据覆盖。"""
    candidates = len(hits or [])
    if case.get("should_refuse") or not case.get("section_groups"):
        return {"mrr": None, "recall@1": None, "recall@5": None, "recall@10": None,
                "evidence": None, "points": [], "candidates": candidates}
    paths = [hit.get("section_path") for hit in (hits or [])[:10]]
    original = case.get("source_section_match") == "substring"
    ranks = [next((rank for rank, path in enumerate(paths, 1)
                   if any(term in (path or "") for term in group)), None)
             if original else next((rank for rank, path in enumerate(paths, 1) if path in group), None)
             for group in case["section_groups"]]
    text = "\n".join(((hit.get("question") or "") + ":" if original else "") + (hit.get("answer") or "") for hit in (hits or [])[:10])
    points = [{"text": point["text"], "covered": ("".join(point["text"].split()) in "".join(text.split()))
               if original else point_covered(point, text)} for point in case.get("points", [])]
    return {
        "mrr": mean((1 / rank if rank else 0) for rank in ranks),
        "recall@1": sum(bool(rank and rank <= 1) for rank in ranks) / len(ranks),
        "recall@5": sum(bool(rank and rank <= 5) for rank in ranks) / len(ranks),
        "recall@10": sum(bool(rank and rank <= 10) for rank in ranks) / len(ranks),
        "evidence": sum(p["covered"] for p in points) / len(points) if points else None,
        "points": points,
        "candidates": candidates,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values), len(values)) if values else (None, 0)


def build(run: dict, results: list[dict], ledger_state: dict | None = None, retrievals: list[dict] | None = None) -> dict:
    """把结果整理成页面和导出共用的报告结构。"""
    cases = {case["id"]: case for case in run["snapshot"]["cases"]}
    done = [r for r in results if r.get("status") == "completed"]
    rows = []
    for result in done:
        case = cases.get(result["id"])
        if not case:
            continue
        rows.append({"result": result, "case": case})

    retrieval_rows, seen = [], set()
    for item in retrievals or []:
        case = cases.get(item["id"])
        if not case or item.get("status", "completed") != "completed":
            continue
        seen.add((item["id"], item["strategy"]))
        retrieval_rows.append({"case": case, "strategy": item["strategy"], "hits": item.get("hits") or []})
    for row in rows:
        key = (row["result"]["id"], row["result"]["strategy"])
        if key not in seen:
            retrieval_rows.append({"case": row["case"], "strategy": key[1], "hits": row["result"].get("hits") or []})
    for row in retrieval_rows:
        row["retrieval"] = case_retrieval(row["case"], row["hits"])

    series = {metric: {strategy: {} for strategy in STRATEGIES}
              for metric in ("mrr", "recall@5", "evidence")}
    buckets = list(BUCKETS)
    if any(c["bucket"] == ABSENT and not c.get("should_refuse") for c in cases.values()):
        buckets.append((ABSENT, "原库外题（可答）"))
    for key, _label in (*buckets, ("overall", "总体")):
        for strategy in STRATEGIES:
            scope = (lambda row: True) if key == "overall" else (lambda row: row["case"]["bucket"] == key)
            retrieval_group = [row for row in retrieval_rows if row["strategy"] == strategy and scope(row)]
            answer_group = [row for row in rows if row["result"]["strategy"] == strategy and scope(row)]
            values = {
                "mrr": [row["retrieval"]["mrr"] for row in retrieval_group],
                "recall@5": [row["retrieval"]["recall@5"] for row in retrieval_group],
                "evidence": [row["retrieval"]["evidence"] for row in retrieval_group],
            }
            for metric, items in values.items():
                value, count = _mean(items)
                series[metric][strategy][key] = {"value": value, "n": count}

    def overall(metric, strategy):
        return series[metric].get(strategy, {}).get("overall", {}).get("value")

    ranked = sorted(((overall("mrr", strategy), strategy) for strategy in STRATEGIES
                     if overall("mrr", strategy) is not None), reverse=True)
    best_mrr, best_strategy = ranked[0] if ranked else (None, "hybrid_rerank")
    colloquial = {strategy: series["mrr"][strategy].get("C_colloquial", {}).get("value") for strategy in STRATEGIES}
    colloquial_best = max(((value, strategy) for strategy, value in colloquial.items() if value is not None), default=(None, best_strategy))
    from_strategy = "bm25"
    cards = {
        "best_mrr": {"value": best_mrr, "strategy": best_strategy},
        "colloquial": {"from_strategy": from_strategy, "from_value": colloquial.get(from_strategy),
                        "to_strategy": colloquial_best[1], "to_value": colloquial_best[0],
                        "delta": (colloquial_best[0] - colloquial[from_strategy])
                        if colloquial_best[0] is not None and colloquial.get(from_strategy) is not None else None},
    }
    quality = generation_report(run, results)
    return {
        "run": {**{k: v for k, v in run.items() if k != "snapshot"}, "config": run["snapshot"]["config"]},
        "quality": quality,
        "meta": {
            "dataset_total": len(run["snapshot"]["cases"]),
            "dataset_version": run.get("dataset_version", "pet300-v1"),
            "knowledge_blocks": len(run["snapshot"]["knowledge"]),
            "embedding": run["snapshot"]["config"].get("embedding_model"),
            "reranker": run["snapshot"]["config"].get("rerank_model"),
        },
        "buckets": [{"key": key, "label": label} for key, label in buckets],
        "series": series,
        "cards": cards,
        "counts": {"completed": len(done), "retrieved": len(retrieval_rows),
                    "failed": sum(r.get("status") == "failed" for r in results),
                    "total": run["total"], "cases": len({r["id"] for r in done})},
    }


def markdown(report: dict) -> str:
    """与页面同源的 Markdown 对比报告。"""
    run = report["run"]
    cards = report["cards"]
    lines = ["# RAG 四策略评估报告", "",
             f"运行 `{run['id']}` · 知识版本 {run['knowledge_version']} · 检索完成 {report['counts']['retrieved']}/{run['total']}"
             f" · 失败 {run['failed']} · 标注版本 {report['meta']['dataset_version']}", "", "## 结论", ""]
    lines.append(f"- 最佳整体 MRR：{LABELS[cards['best_mrr']['strategy']]} {cards['best_mrr']['value']:.3f}" if cards['best_mrr']['value'] is not None else "- 最佳整体 MRR：暂无")
    colloquial = cards["colloquial"]
    if colloquial["delta"] is not None:
        lines.append(f"- 口语桶 MRR 提升：{LABELS[colloquial['from_strategy']]} {colloquial['from_value']:.3f} → "
                     f"{LABELS[colloquial['to_strategy']]} {colloquial['to_value']:.3f}（+{colloquial['delta']:.3f}）")
    def table(metric, title, note):
        lines.extend(["", f"## {title}", "", note, "",
                      "| 分桶 | " + " | ".join(LABELS[s] for s in STRATEGIES) + " |",
                      "| --- | " + " | ".join("---:" for _ in STRATEGIES) + " |"])
        for bucket in (*report["buckets"], {"key": "overall", "label": "总体"}):
            cells = []
            for strategy in STRATEGIES:
                cell = report["series"][metric][strategy].get(bucket["key"], {})
                cells.append("—" if cell.get("value") is None else f"{cell['value']:.3f}")
            lines.append(f"| {bucket['label']} | " + " | ".join(cells) + " |")

    table("mrr", "检索排序 MRR", "所需章节在 Top-10 中最早出现位置的倒数；多章节题按章节组平均。")
    table("recall@5", "Recall@5", "Top-5 覆盖的必需章节组比例。")
    table("evidence", "证据覆盖", "Top-10 召回原文中出现的标准要点比例，机械匹配，不调用模型。")
    quality = report.get("quality", {})
    if quality.get("enabled"):
        lines.extend(["", "## 生成质量（大模型端到端）", "",
                      f"混合 + 重排；生成 / 裁判模型 `{quality['model']}`；完成 {quality['completed']}/{quality['total']}；失败 {quality['failed']}。",
                      f"裁判版本：{quality['rubric_label']}。{quality['rubric_definition']}",
                      "", "| 分桶 | 答案要点覆盖率 | 有效题数 |", "| --- | ---: | ---: |"])
        for bucket in (*report["buckets"], {"key": "overall", "label": "总体"}):
            cell = quality["coverage"].get(bucket["key"], {"value": None, "n": 0})
            value = "—" if cell["value"] is None else f"{cell['value']:.1%}"
            lines.append(f"| {bucket['label']} | {value} | {cell['n']} |")
        lines.extend(["", "## 上线管线表现", ""])
        for key, label in (("answer_complete", "完整回答率"), ("faithfulness", "忠实度"), ("correct_refusal", "库外问题拒答通过率")):
            cell = quality["metrics"][key]
            value = "—" if cell["value"] is None else f"{cell['value']:.1%}"
            lines.append(f"- {label}：{value}（有效样本 {cell['n']}）")
        if quality['mixed_versions']:
            lines.append("- 裁判版本混用，不合并拒答通过率。")
        else:
            lines.append(f"- 库外问题拒答通过：{quality['refusal_passed']}/{quality['metrics']['correct_refusal']['n']} 题。")
        if quality['completed'] != 300 or run['failed'] != 0 or quality['metrics']['correct_refusal']['n'] != 60:
            lines.append("- 质量验收要求完成 300 题、失败 0、拒答有效题数 60；当前结果未满足。")
        lines.append("- 可答误拒的要点覆盖为 0；拒答和无事实答案不计忠实度；应拒答按题目标注判断。失败不计分。")
    return "\n".join(lines) + "\n"


def generation_report(run: dict, results: list[dict]) -> dict:
    """仅汇总新版单策略生成结果，旧运行仍按当时口径展示。"""
    enabled = run.get("mode") == "end_to_end"
    selected = [r for r in results if r.get("strategy") == "hybrid_rerank"] if enabled else []
    done = [r for r in selected if r.get("status") == "completed"]
    versions = sorted({r.get("judgment", {}).get("rubric_version") or "旧版未记录" for r in done})
    if not versions and run["snapshot"].get("rubric_version"):
        versions = [run["snapshot"]["rubric_version"]]
    mixed = len(versions) > 1
    cases = {c["id"]: c for c in run["snapshot"]["cases"]}
    coverage = {}
    for key in (*dict(BUCKETS), ABSENT, "overall"):
        group = [r for r in done if r["id"] in cases and (key == "overall" or cases[r["id"]]["bucket"] == key)]
        value, n = _mean([] if mixed else [r.get("metrics", {}).get("answer_coverage") for r in group])
        coverage[key] = {"value": value, "n": n}
    metrics = {}
    for key in ("answer_coverage", "answer_complete", "faithfulness", "correct_refusal"):
        value, n = _mean([] if mixed else [r.get("metrics", {}).get(key) for r in done])
        metrics[key] = {"value": value, "n": n}
    label = "、".join(versions) if versions else "旧版未记录"
    definition = ("版本混用，不可比较，不合并比率。" if mixed else
                  "核心所问事项均明确未知且事实均有依据才通过。" if versions == ["evidence-statements-v4"] else
                  "v3 要求整题拒答且事实均有依据。" if versions == ["evidence-statements-v3"] else
                  "按该运行保存的历史裁判口径展示。")
    return {"enabled": enabled, "strategy": "hybrid_rerank", "rubric_versions": versions,
            "rubric_label": label, "rubric_definition": definition, "mixed_versions": mixed,
            "model": run["snapshot"]["config"].get("llm_model"),
            "total": run.get("generation_total", 0), "generated": sum("generation" in r for r in selected),
            "completed": len(done), "failed": sum(r.get("status") == "failed" for r in selected),
            "coverage": coverage, "metrics": metrics,
            "refusal_passed": None if mixed else sum(r.get("metrics", {}).get("correct_refusal") == 1 for r in done)}
