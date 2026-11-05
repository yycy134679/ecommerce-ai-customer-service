"""从历史裁判结果读取个案，人工结论单独保存。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

LEDGER_STRATEGY = "hybrid_rerank"

ReviewStatus = Literal["pending", "confirmed", "false_positive", "uncertain"]
STATUS_LABELS = {"pending": "待审阅", "confirmed": "确认编造", "false_positive": "裁判误判", "uncertain": "暂无法判断"}


def case_record(run: dict, result: dict, reviews: Sequence[dict] = ()) -> dict | None:
    if result.get("status") != "completed" or result.get("strategy") != LEDGER_STRATEGY:
        return None
    judgment = result.get("judgment", result)
    flagged = [(i, c) for i, c in enumerate(judgment.get("claims", [])) if c.get("supported") is False]
    if not flagged:
        return None
    generation = result.get("generation", result)
    saved = {(r["case_id"], r["strategy"], r["claim_index"]): r for r in reviews if r["run_id"] == run["id"]}
    claims = []
    for index, claim in flagged:
        review = saved.get((result["id"], result["strategy"], index), {})
        claims.append({"index": index, "text": claim["text"], "reason": claim.get("reason", ""),
                       "citations": claim.get("citations", []),
                       "review": {"status": review.get("status", "pending"), "note": review.get("note", ""),
                                  "updated_at": review.get("updated_at")}})
    case = next((c for c in run["snapshot"]["cases"] if c["id"] == result["id"]), {})
    counts = {status: sum(c["review"]["status"] == status for c in claims) for status in STATUS_LABELS}
    return {"run_id": run["id"], "case_id": result["id"], "strategy": result["strategy"],
            "rubric_version": judgment.get("rubric_version", "旧版未记录"),
            "created_at": run.get("created_at"), "model": run["snapshot"]["config"].get("llm_model"),
            "dataset_version": run.get("dataset_version", "未记录"), "knowledge_version": run.get("knowledge_version", "未记录"),
            "query": result.get("query", case.get("query", "")), "bucket": result.get("bucket", case.get("bucket", "")),
            "answer": generation.get("answer", ""), "sources": generation.get("sources", []), "claims": claims,
            "counts": counts, "claim_count": len(claims), "reviewed_count": len(claims) - counts["pending"]}


def summary(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in {"answer", "sources", "claims"}}


class ClaimLedger:
    def __init__(self, storage):
        self.storage = storage

    def cases(self, run_id: str | None = None) -> list[dict]:
        runs = [self.storage.get_run(run_id)] if run_id else self.storage.runs()
        records = []
        for run in runs:
            if "snapshot" not in run:
                run = self.storage.get_run(run["id"])
            reviews = self.storage.claim_reviews(run["id"])
            for result in self.storage.results(run["id"]):
                record = case_record(run, result, reviews)
                if record is not None:
                    records.append(record)
        return sorted(records, key=lambda c: (c["created_at"] or "", c["run_id"], c["case_id"], c["strategy"]), reverse=True)

    def listing(self, run_id=None, status="pending", page=1):
        records = self.cases(run_id)
        counts = {state: sum(r["counts"][state] for r in records) for state in STATUS_LABELS}
        counts["all"] = sum(counts.values())
        selected = [r for r in records if status == "all" or r["counts"][status]]
        size = 20
        return {"items": [summary(r) for r in selected[(page - 1) * size:page * size]],
                "page": page, "page_size": size, "pages": (len(selected) + size - 1) // size,
                "total": len(selected), "scope_total": len(records), "counts": counts}

    def detail(self, run_id, case_id, strategy):
        run = self.storage.get_run(run_id)
        result = self.storage.get_result(run_id, case_id, strategy)
        record = case_record(run, result, self.storage.claim_reviews(run_id)) if result else None
        if record is None:
            raise KeyError("台账个案不存在")
        return record

    def save(self, run_id, case_id, strategy, claim_index, status, note):
        record = self.detail(run_id, case_id, strategy)
        if not any(c["index"] == claim_index for c in record["claims"]):
            raise KeyError("裁判标记的陈述不存在")
        if status not in STATUS_LABELS:
            raise ValueError("未知审阅状态")
        self.storage.save_claim_review(run_id, case_id, strategy, claim_index, status, note)
        return self.detail(run_id, case_id, strategy)


def markdown(records: list[dict]) -> str:
    lines = ["", "## 编造个案台账", "", "人工结论与原裁判评分分开保存。", ""]
    lines.extend([f"- 涉及题目数（按运行计）：{len(records)}。",
                  f"- 裁判标记陈述数：{sum(r['claim_count'] for r in records)}。",
                  f"- 人工确认编造数：{sum(r['counts']['confirmed'] for r in records)}。", ""])
    if not records:
        return "\n".join([*lines, "暂无裁判标记的无依据陈述。", ""])
    from .data import LABELS
    for record in records:
        lines.extend([f"### {record['case_id']} · {LABELS.get(record['strategy'], record['strategy'])}", "",
                      f"运行：`{record['run_id']}`；模型：`{record['model']}`；标注：{record['dataset_version']}；知识：{record['knowledge_version']}；裁判规则：{record['rubric_version']}。",
                      "", record["query"], "", "生成答案：", "", record["answer"], ""])
        for claim in record["claims"]:
            review = claim["review"]
            lines.extend([f"- 陈述 {claim['index'] + 1}：{claim['text']}",
                          f"  - 裁判理由：{claim['reason']}", f"  - 人工结论：{STATUS_LABELS[review['status']]}",
                          f"  - 备注：{review['note'] or '无'}", f"  - 更新时间：{review['updated_at'] or '尚未审阅'}"])
        lines.append("")
    return "\n".join(lines)
