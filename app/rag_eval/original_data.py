"""原项目 300 题题集加载与筛选。

题集保持原项目的 ``expect_section``、``expect_sections_all``、``expect_points``
和 ``should_refuse`` 字段；这里不做 pet300-v2 的修正标注转换。
"""
from __future__ import annotations

import json
from pathlib import Path

from .data import DATASET_DIR
from .original_caliber import ABSENT_BUCKET, BUCKET_LABELS, GRADED_BUCKETS

ORIGINAL_DATASET = DATASET_DIR / "eval_ch04.jsonl"
DATASET_VERSION = "python-original-20261029"


def load_cases(path: Path = ORIGINAL_DATASET) -> list[dict]:
    """读取并校验原题；题号重复、字段缺失或分桶未知时直接报错。"""
    if not path.exists():
        raise FileNotFoundError(f"原项目题集不存在：{path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("原项目题集为空")
    seen: set[str] = set()
    cases: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("题集每行必须是对象")
        item_id = row.get("id")
        bucket = row.get("bucket")
        query = row.get("query")
        if not isinstance(item_id, str) or not item_id or item_id in seen:
            raise ValueError("原项目题号为空或重复")
        if bucket not in BUCKET_LABELS or bucket == "overall":
            raise ValueError(f"原项目题 {item_id} 的分桶未知：{bucket!r}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"原项目题 {item_id} 的问题为空")
        if not isinstance(row.get("should_refuse"), bool):
            raise ValueError(f"原项目题 {item_id} 缺少拒答标记")
        groups = row.get("expect_sections_all") or [row.get("expect_section") or []]
        groups = [group if isinstance(group, list) else [group] for group in groups]
        groups = [[term for term in group if isinstance(term, str) and term] for group in groups]
        groups = [group for group in groups if group]
        if bucket in GRADED_BUCKETS and not groups:
            raise ValueError(f"可答题 {item_id} 的章节组为空")
        points = row.get("expect_points") or []
        if not isinstance(points, list) or any(not isinstance(point, str) or not point for point in points):
            raise ValueError(f"原项目题 {item_id} 的答案要点无效")
        if bucket in GRADED_BUCKETS and not points:
            raise ValueError(f"可答题 {item_id} 缺少答案要点")
        if bucket == ABSENT_BUCKET and not row["should_refuse"]:
            raise ValueError(f"库外题 {item_id} 未标记为应拒答")
        seen.add(item_id)
        cases.append(
            {
                "dataset_version": DATASET_VERSION,
                "id": item_id,
                "bucket": bucket,
                "query": query,
                "expect_section": row.get("expect_section"),
                "expect_sections_all": row.get("expect_sections_all"),
                "section_groups": groups,
                "expect_points": points,
                "points": [{"text": point, "alternatives": []} for point in points],
                "should_refuse": row["should_refuse"],
                "issues": [],
                "source_section_match": "substring",
                "raw": row,
            }
        )
    return cases


def select_cases(cases: list[dict], *, ids: list[str] | None = None,
                 buckets: list[str] | None = None, limit: int | None = None) -> list[dict]:
    """按题号、分桶和数量筛选；保留原题顺序。"""
    selected = cases
    if ids:
        wanted = set(ids)
        missing = wanted - {case["id"] for case in selected}
        if missing:
            raise ValueError("含不存在的题号：" + "、".join(sorted(missing)))
        selected = [case for case in selected if case["id"] in wanted]
    if buckets:
        wanted = set(buckets)
        unknown = wanted - {case["bucket"] for case in cases}
        if unknown:
            raise ValueError("含不存在的分桶：" + "、".join(sorted(unknown)))
        selected = [case for case in selected if case["bucket"] in wanted]
    if limit is not None:
        if limit < 1:
            raise ValueError("小样本数量必须大于 0")
        selected = selected[:limit]
    if not selected:
        raise ValueError("请选择至少一道题")
    return selected


def bucket_counts(cases: list[dict]) -> dict[str, int]:
    counts = {bucket: 0 for bucket in (*GRADED_BUCKETS, ABSENT_BUCKET)}
    for case in cases:
        counts[case["bucket"]] = counts.get(case["bucket"], 0) + 1
    return counts
