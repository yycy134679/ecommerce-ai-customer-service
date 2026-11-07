from __future__ import annotations

import csv
import json
from pathlib import Path

EVALUATIONS_DIR = Path(__file__).resolve().parents[2] / "evaluations"
DATASET_DIR = EVALUATIONS_DIR / "original"
CURRENT_POLICY = EVALUATIONS_DIR / "current-shipping-20261029.json"
STRATEGIES = ("dense", "bm25", "hybrid", "hybrid_rerank")
LABELS = {"dense": "纯向量", "bm25": "纯 BM25", "hybrid": "混合 RRF", "hybrid_rerank": "混合 + 重排"}


def load_dataset(root: Path = DATASET_DIR) -> list[dict]:
    original = root / "eval_ch04.jsonl"
    if original.exists():
        source = [json.loads(line) for line in original.read_text(encoding="utf-8").splitlines() if line.strip()]
        policy = json.loads(CURRENT_POLICY.read_text(encoding="utf-8")) if root == DATASET_DIR else None
        changes = policy["cases"] if policy else {}
        if not set(changes) <= {item["id"] for item in source}:
            raise ValueError("运费标注对应的题号不存在")
        cases = []
        for item in source:
            if item["id"] in changes:
                change = changes[item["id"]]
                if item.get("expect_points") != change["original_points"]:
                    raise ValueError(f"题目 {item['id']} 的原始标注发生变化")
                item = {**item, "expect_points": change["points"]}
                # 拒答标签与章节组可选覆盖；同样先核对原值，防止原题被改后覆盖层静默生效。
                if "should_refuse" in change:
                    if item["should_refuse"] != change["original_should_refuse"]:
                        raise ValueError(f"题目 {item['id']} 的原始拒答标签发生变化")
                    item["should_refuse"] = change["should_refuse"]
                if "sections" in change:
                    item["expect_sections_all"] = change["sections"]
            groups = item.get("expect_sections_all") or [item["expect_section"]]
            groups = [group if isinstance(group, list) else [group] for group in groups]
            points = item.get("expect_points", [])
            cases.append({"dataset_version": policy["version"] if policy else "python-original-20261029", "id": item["id"],
                          "bucket": item["bucket"], "query": item["query"],
                          "expect_section": " + ".join(" / ".join(group) for group in groups),
                          "expect_points": " | ".join(points), "should_refuse": item["should_refuse"],
                          "section_groups": groups, "points": [{"text": point, "alternatives": []} for point in points],
                          "issues": [], "source_section_match": "substring", "raw": item})
        if len({case["id"] for case in cases}) != len(cases):
            raise ValueError("原项目评估题号重复")
        return cases
    with (root / "raw.csv").open(encoding="utf-8-sig", newline="") as file:
        raw = list(csv.DictReader(file))
    document = json.loads((root / "annotations.json").read_text())
    annotations = document["cases"]
    by_id = {item["id"]: item for item in annotations}
    cases = []
    for row in raw:
        keys = list(row)
        item_id, bucket, query, section, points, refuse = (row[k] for k in keys)
        annotation = by_id[item_id]
        if document["version"] == "pet300-v2":
            section = " + ".join(" / ".join(group) for group in annotation["section_groups"])
            points = " | ".join(point["text"] for point in annotation["points"])
        cases.append({"dataset_version": document["version"], "id": item_id, "bucket": bucket, "query": query,
                      "expect_section": section, "expect_points": points,
                      "should_refuse": refuse == "是", "raw": row, **annotation})
    if len({c["id"] for c in cases}) != len(cases) or set(by_id) != {c["id"] for c in cases}:
        raise ValueError("题号重复或标注与原始题集不一致")
    return cases


def ranking_metrics(hits: list[dict], groups: list[list[str]], should_refuse: bool) -> dict:
    if should_refuse or not groups:
        return {"recall@1": None, "recall@5": None, "recall@10": None, "mrr@10": None}
    paths = [hit["section_path"] for hit in hits]
    result = {f"recall@{k}": sum(bool(set(paths[:k]) & set(g)) for g in groups) / len(groups) for k in (1, 5, 10)}
    relevant = {p for g in groups for p in g}
    result["mrr@10"] = next((1 / n for n, path in enumerate(paths[:10], 1) if path in relevant), 0)
    return result


def summarize(results: list[dict]) -> dict:
    summary = {}
    for strategy in STRATEGIES:
        selected = [r for r in results if r["strategy"] == strategy]
        done = [r for r in selected if r["status"] == "completed"]
        metrics = {}
        for key in ("recall@1", "recall@5", "recall@10", "mrr@10", "evidence_coverage", "evidence_complete",
                    "answer_coverage", "answer_complete", "faithfulness", "false_refusal", "correct_refusal"):
            values = [r["metrics"][key] for r in done if r["metrics"].get(key) is not None]
            metrics[key] = sum(values) / len(values) if values else None
            metrics[key + "_n"] = len(values)
        summary[strategy] = {"completed": len(done), "failed": sum(r["status"] == "failed" for r in selected), **metrics}
    return summary
