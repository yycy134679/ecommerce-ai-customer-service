"""离线检查 pet300 原始题集与逐题标注。

用法：uv run python evaluations/pet300/validate.py [--kb-dir DIR]
默认从 KB_DIR 或项目 knowledge/ 读取六份知识原文。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_HEADER = [
    "id",
    "桶(bucket)",
    "问题(query)",
    "期望章节(expect_section)",
    "标准要点(expect_points)",
    "应拒答(should_refuse)",
]
BUCKETS = {"A_policy", "B_model", "C_colloquial", "E_multi", "D_absent"}
ISSUE_KINDS = {"标注与原文冲突", "库内规则互相冲突", "原文未规定"}


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def load_heading_paths(kb_dir: Path) -> set[str]:
    paths: set[str] = set()
    for file in sorted(kb_dir.glob("*.md")):
        h1 = h2 = None
        for line in file.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^(#{1,3}) (.+)$", line)
            if not match:
                continue
            level, title = len(match.group(1)), match.group(2).strip()
            if level == 1:
                h1, h2 = title, None
                paths.add(title)
            elif level == 2:
                h2 = title
                paths.add(f"{h1} > {title}")
            else:
                paths.add(f"{h1} > {h2} > {title}")
    return paths

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=Path(os.environ.get("KB_DIR", str(HERE.parents[1] / "knowledge"))),
    )
    parser.add_argument("--annotations", type=Path, default=HERE / "annotations.json")
    args = parser.parse_args()
    errors: list[str] = []

    with (HERE / "raw.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        if reader.fieldnames != EXPECTED_HEADER:
            fail(errors, f"raw.csv 表头不一致：{reader.fieldnames}")

    if len(rows) != 300:
        fail(errors, f"raw.csv 应有 300 行，实际 {len(rows)}")
    ids = [row.get("id", "") for row in rows]
    if len(set(ids)) != len(ids):
        fail(errors, "raw.csv 存在重复题号")
    counts = Counter(row.get("桶(bucket)", "") for row in rows)
    if set(counts) != BUCKETS or any(value != 60 for value in counts.values()):
        fail(errors, f"五个桶应各 60 题，实际 {dict(counts)}")
    refusals = Counter(row.get("应拒答(should_refuse)", "") for row in rows)
    if refusals != {"否": 240, "是": 60}:
        fail(errors, f"应拒答应为否 240、是 60，实际 {dict(refusals)}")
    for row in rows:
        for key in EXPECTED_HEADER:
            if row.get(key) is None:
                fail(errors, f"{row.get('id')} 缺少字段 {key}")

    annotation = json.loads(args.annotations.read_text(encoding="utf-8"))
    revised = annotation.get("version") == "pet300-v2"
    if annotation.get("version") not in {"pet300-v1", "pet300-v2"}:
        fail(errors, "不支持的标注版本")
    previous = json.loads((HERE / "annotations.v1.json").read_text())["cases"] if revised else []
    previous_by_id = {case["id"]: case for case in previous}
    cases = annotation.get("cases", [])
    if len(cases) != 300:
        fail(errors, f"annotations.json 应有 300 个 case，实际 {len(cases)}")
    case_ids = [case.get("id", "") for case in cases]
    if len(set(case_ids)) != len(case_ids) or set(case_ids) != set(ids):
        fail(errors, "annotations.json 题号与 raw.csv 不一致或重复")
    raw_by_id = {row["id"]: row for row in rows}

    kb_dir = args.kb_dir
    heading_paths = load_heading_paths(kb_dir) if kb_dir.is_dir() else set()
    if not heading_paths:
        fail(errors, f"未读到知识原文：{kb_dir}")
    source_text = re.sub(
        r"\s+", "", "".join(path.read_text(encoding="utf-8") for path in sorted(kb_dir.glob("*.md")))
    )

    issue_counter: Counter[str] = Counter()
    issue_cases: set[str] = set()
    for case in cases:
        case_id = case.get("id", "")
        expected = {"id", "section_groups", "points", "issues"}
        if revised:
            expected.add("should_refuse")
            if "resolution" in case:
                expected.add("resolution")
            if not isinstance(case.get("should_refuse"), bool):
                fail(errors, f"{case_id} should_refuse 必须为布尔值")
        if set(case) != expected:
            fail(errors, f"{case_id} 字段应为 id/section_groups/points/issues")
        groups = case.get("section_groups")
        points = case.get("points")
        issues = case.get("issues")
        if not isinstance(groups, list) or not isinstance(points, list) or not isinstance(issues, list):
            fail(errors, f"{case_id} section_groups/points/issues 必须是数组")
            continue
        is_absent = case["should_refuse"] if revised else raw_by_id.get(case_id, {}).get("桶(bucket)") == "D_absent"
        if is_absent:
            if groups or points:
                fail(errors, f"{case_id} 应拒答，section_groups 和 points 必须为空")
        else:
            if not groups or not points:
                fail(errors, f"{case_id} 可回答题必须有章节组和评分要点")
        for group in groups:
            if not isinstance(group, list) or not group:
                fail(errors, f"{case_id} 存在空章节组")
                continue
            for path in group:
                if path not in heading_paths:
                    fail(errors, f"{case_id} 章节路径不存在：{path}")
        for index, point in enumerate(points):
            if set(point) != {"text", "alternatives"}:
                fail(errors, f"{case_id} 第 {index} 个要点字段应为 text/alternatives")
                continue
            if not isinstance(point["text"], str) or not point["text"].strip():
                fail(errors, f"{case_id} 第 {index} 个要点 text 为空")
            alternatives = point["alternatives"]
            if not isinstance(alternatives, list) or any(not isinstance(x, str) or not x.strip() for x in alternatives):
                fail(errors, f"{case_id} 第 {index} 个要点 alternatives 必须是字符串数组")
            if point["text"] in alternatives:
                fail(errors, f"{case_id} 第 {index} 个要点 alternatives 重复了 text")
        resolution = case.get("resolution")
        if revised:
            old = previous_by_id.get(case_id, {})
            if bool(old.get("issues")) != bool(resolution):
                fail(errors, f"{case_id} 原冲突须逐题保留修正记录")
            if resolution:
                prior = {**old, "should_refuse": raw_by_id[case_id]["应拒答(should_refuse)"] == "是"}
                if resolution.get("previous") != prior:
                    fail(errors, f"{case_id} 原标注与留档不一致")
                if not resolution.get("reason") or not resolution.get("sections") or not resolution.get("quotes"):
                    fail(errors, f"{case_id} 修正缺少原因或依据")
                for path in resolution.get("sections", []):
                    if path not in heading_paths:
                        fail(errors, f"{case_id} 修正依据章节不存在：{path}")
                for quote in resolution.get("quotes", []):
                    if re.sub(r"\s+", "", quote) not in source_text:
                        fail(errors, f"{case_id} 修正依据不在当前知识中：{quote[:40]}")
            elif {k: v for k, v in case.items() if k != "should_refuse"} != old:
                fail(errors, f"{case_id} 未登记修正却改动了原标注")
        for issue in issues:
            if set(issue) != {"kind", "reason", "sections", "quotes"}:
                fail(errors, f"{case_id} issue 字段应为 kind/reason/sections/quotes")
                continue
            if issue["kind"] not in ISSUE_KINDS:
                fail(errors, f"{case_id} issue kind 不在约定值：{issue['kind']}")
            issue_counter[issue["kind"]] += 1
            issue_cases.add(case_id)
            if not issue["reason"].strip() or not issue["sections"] or not issue["quotes"]:
                fail(errors, f"{case_id} issue 缺少 reason/sections/quotes")
            for path in issue["sections"]:
                if path not in heading_paths:
                    fail(errors, f"{case_id} issue 章节路径不存在：{path}")
            for quote in issue["quotes"]:
                if re.sub(r"\s+", "", quote) not in source_text:
                    fail(errors, f"{case_id} issue 引文不在知识原文中：{quote[:40]}")

    if errors:
        print(f"检查失败：{len(errors)} 项")
        for error in errors[:50]:
            print(f"- {error}")
        return 1

    print("检查通过")
    print(f"题目：{len(rows)}；桶：{dict(counts)}；应拒答：{dict(refusals)}")
    print(f"标注：{len(cases)}；冲突题：{len(issue_cases)}；issue：{sum(issue_counter.values())}；{dict(issue_counter)}")
    print(f"版本：{annotation['version']}；已修正：{sum(bool(c.get('resolution')) for c in cases)} 题；当前应拒答：{sum(c.get('should_refuse', c['id'].startswith('D')) for c in cases)} 题")
    print(f"章节路径：{len(heading_paths)}；知识目录：{kb_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
