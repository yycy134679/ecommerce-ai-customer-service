"""评估兼容入口；CLI和网页共用app.rag_eval引擎。旧纯指标函数供旧调用使用。"""
from __future__ import annotations

def retrieval_metrics(sections: list[str], relevant: list[str]) -> dict:
    if not relevant:
        return {"recall@1": None, "recall@5": None, "recall@10": None, "mrr": None}
    truth = set(relevant)
    result = {f"recall@{k}": len(set(sections[:k]) & truth) / len(truth) for k in (1, 5, 10)}
    result["mrr"] = next((1 / rank for rank, section in enumerate(sections[:10], 1) if section in truth), 0)
    return result


def aggregate(rows: list[dict]) -> dict:
    result = {}
    for metric in ("recall@1", "recall@5", "recall@10", "mrr", "faithfulness"):
        values = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = sum(values) / len(values) if values else None
        result[metric + "_n"] = len(values)
    result["n"] = len(rows)
    result["refusal_rate"] = sum(r["refused"] for r in rows) / len(rows)
    answerable = [r for r in rows if r["answerable"]]
    result["answerable_coverage"] = sum(not r["refused"] for r in answerable) / len(answerable) if answerable else None
    outside = [r for r in rows if not r["answerable"]]
    result["outside_refusal_rate"] = sum(r["refused"] for r in outside) / len(outside) if outside else None
    return result


def main():
    from ..rag_eval.cli import main as evaluate_main
    evaluate_main()


if __name__ == "__main__":
    main()
