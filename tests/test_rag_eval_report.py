from app.rag_eval import report
import asyncio
from types import SimpleNamespace

from app.rag_eval import retrieval_pass
from app.rag_eval.storage import RunStorage


def case(case_id, bucket="A_policy", groups=None, points=None, should_refuse=False):
    return {"id": case_id, "bucket": bucket, "query": f"问题{case_id}", "should_refuse": should_refuse,
            "section_groups": groups if groups is not None else [["政策 > 退货"]],
            "points": points if points is not None else [{"text": "7 天无理由", "alternatives": ["七天无理由"]}],
            "issues": [], "expect_section": "", "expect_points": ""}


def result(case_id, strategy, hits, answer=0.8, refused=False, claims=None):
    return {"id": case_id, "bucket": "A_policy", "strategy": strategy, "status": "completed",
            "metrics": {"answer_coverage": answer, "answer_complete": float(answer == 1), "faithfulness": 1.0,
                        "correct_refusal": float(refused) if case_id.startswith("D") else None},
            "hits": hits, "answer": "回答", "sources": [], "claims": claims or [], "refused": refused}


def hit(path, text="支持 7 天无理由退货。"):
    return {"section_path": path, "answer": text, "score": 1.0, "rank": 1}


def test_group_mrr_and_recall_use_every_required_group():
    target = case("A1", groups=[["甲"], ["乙"]])
    value = report.case_retrieval(target, [hit("甲"), hit("错"), hit("错"), hit("错"), hit("错"), hit("乙")])
    assert value["mrr"] == (1 + 1 / 6) / 2
    assert value["recall@1"] == 0.5
    assert value["recall@5"] == 0.5
    assert value["recall@10"] == 1


def test_evidence_coverage_matches_original_text_not_model_judgment():
    target = case("A2", points=[{"text": "7天无理由", "alternatives": ["七天无理由"]},
                                 {"text": "不影响二次销售", "alternatives": []}])
    value = report.case_retrieval(target, [hit("政策 > 退货", "支持七天无理由退货，商品完好。")])
    assert value["evidence"] == 0.5
    assert [p["covered"] for p in value["points"]] == [True, False]


def test_refusal_cases_are_excluded_from_retrieval_and_counted_separately():
    absent = case("D1", bucket="D_absent", groups=[], points=[], should_refuse=True)
    value = report.case_retrieval(absent, [hit("任意")])
    assert value["mrr"] is None and value["evidence"] is None and value["candidates"] == 1


def test_report_series_cards_and_ledger():
    cases = [case("A1"), case("A2"), case("D1", bucket="D_absent", groups=[], points=[], should_refuse=True)]
    hits = [hit("政策 > 退货")]
    results = [result("A1", "dense", hits, answer=0.5), result("A1", "bm25", hits, answer=1.0),
               result("A2", "dense", [hit("错", "无关")], answer=0.0, claims=[{"text": "编造", "supported": False, "reason": "证据没有"}]),
               result("D1", "dense", [hit("任意")], refused=True), {"id": "A2", "strategy": "bm25", "status": "failed", "bucket": "A_policy"}]
    run = {"id": "r1", "status": "running", "total": 12, "completed": 5, "failed": 1, "knowledge_version": "k / 52 块",
           "snapshot": {"cases": cases, "knowledge": [{}] * 52,
                        "config": {"embedding_model": "e", "rerank_model": "r", "llm_model": "j"}}}
    data = report.build(run, results, {"A2": {"disposition": "已解决", "note": "补了原文"}})
    assert data["series"]["mrr"]["dense"]["A_policy"]["value"] == 0.5
    assert data["series"]["mrr"]["dense"]["overall"]["n"] == 2
    assert data["series"]["evidence"]["dense"]["A_policy"]["value"] == 0.5
    assert "answer" not in data["series"]
    assert "refusal" not in data["cards"]
    assert "ledger" not in data
    assert "端到端" not in report.markdown(data)


def test_retrieval_pass_fills_charts_before_answers():
    cases = [case("A1"), case("A2")]
    retrievals = [{"id": "A1", "strategy": "dense", "hits": [hit("政策 > 退货")]},
                  {"id": "A1", "strategy": "bm25", "hits": [hit("错")]},
                  {"id": "A2", "strategy": "dense", "hits": [hit("错", "无关")]}]
    run = {"id": "r", "status": "running", "total": 8, "completed": 0, "failed": 0, "retrieved": 3,
           "knowledge_version": "k", "snapshot": {"cases": cases, "knowledge": [{}], "config": {}}}
    data = report.build(run, [], None, retrievals)
    assert data["counts"]["retrieved"] == 3 and data["counts"]["completed"] == 0
    assert data["series"]["mrr"]["dense"]["overall"]["value"] == 0.5
    assert data["series"]["mrr"]["bm25"]["overall"]["value"] == 0
    assert "answer" not in data["series"]
    assert "ledger" not in data


def test_retrieval_pass_saves_every_combo_without_generating(tmp_path, monkeypatch):
    class FakeKB:
        def __init__(self, *args, **kwargs):
            pass
        def search_with_scores(self, query):
            return [{"section_path": "政策 > 退货", "answer": "支持 7 天无理由退货"}]

    async def plan(case):
        return {"normalized": case["query"], "expanded": case["query"], "vector": [1, 0]}

    monkeypatch.setattr(retrieval_pass, "KnowledgeBase", FakeKB)
    storage = RunStorage(tmp_path)
    engine = SimpleNamespace(plan=plan, database=None, store=None, reranker=None, guard=None,
                             settings=SimpleNamespace(retrieval_min_score=0, rerank_min_score=0))
    run = {"id": "r1", "total": 8, "status": "running"}
    storage.save_run(run)
    asyncio.run(retrieval_pass.run(engine, storage, "r1", [case("A1"), case("A2")], run, lambda _: False))
    assert len(storage.retrievals("r1")) == 8
    assert run["retrieved"] == 8
    assert storage.results("r1") == []
