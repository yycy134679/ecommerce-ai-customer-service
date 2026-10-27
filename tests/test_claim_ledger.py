"""台账只使用历史裁判结果，人工审阅与原评分分开保存。"""
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from app.rag_eval.ledger import ClaimLedger, case_record
from app.rag_eval.manager import EvaluationManager
from app.rag_eval.storage import RunStorage
from tests.test_rag_eval import FakeEngine, app_with_knowledge, no_retrieval, small_case


def run_record(run_id, modern=True):
    return {"id": run_id, "mode": "end_to_end" if modern else "legacy", "status": "completed",
            "created_at": "2026-10-24T01:00:00Z" if modern else "2026-10-23T01:00:00Z",
            "updated_at": "2026-10-24T01:01:00Z", "total": 4, "completed": 4, "failed": 0,
            "generation_total": 1 if modern else 0, "knowledge_version": "当时知识库 / 52 块",
            "dataset_version": "pet300-v2" if modern else "pet300-v1", "issue_count": 0,
            "snapshot": {"cases": [small_case()], "knowledge": [], "config": {"llm_model": "历史模型"}}}


def result_record(modern=True, strategy="hybrid_rerank", case_id="T1"):
    claims = [{"text": "有证据", "supported": True, "reason": "支持"},
              {"text": "保证明天到账", "supported": False, "reason": "原文没有保证", "citations": []},
              {"text": "另一个支持事实", "supported": True, "reason": "支持"},
              {"text": "赠送额外商品", "supported": False, "reason": "证据未提及赠送"}]
    generation = {"answer": "无法确认，但保证明天到账并赠送额外商品。", "refused": True,
                  "sources": [{"citation": 1, "section_path": "当时章节", "answer": "历史原文，保留完整条件。"}]}
    common = {"id": case_id, "strategy": strategy, "bucket": "A_policy", "status": "completed",
              "metrics": {"faithfulness": .5}, "hits": [{"answer": "不该被当成生成证据的候选"}]}
    return {**common, **({"generation": generation, "judgment": {"claims": claims}} if modern else {**generation, "claims": claims})}


@pytest.fixture
def ledger_store(tmp_path):
    store = RunStorage(tmp_path / "runs")
    for modern, rid in ((False, "old"), (True, "new")):
        store.save_run(run_record(rid, modern))
        for strategy in (["hybrid_rerank"] if modern else ["dense", "bm25", "hybrid", "hybrid_rerank"]):
            store.save_result(rid, result_record(modern, strategy))
    for status in ("failed", "generated"):
        store.save_result("new", {**result_record(case_id=status), "status": status})
    return store


def test_legacy_and_modern_candidates_keep_original_indices_and_snapshot(ledger_store):
    ledger = ClaimLedger(ledger_store)
    data = ledger.listing()
    assert data["total"] == 2 and data["counts"]["all"] == data["counts"]["pending"] == 4
    assert data["items"][0]["run_id"] == "new"
    assert "answer" not in data["items"][0] and "sources" not in data["items"][0]
    for modern, rid in ((False, "old"), (True, "new")):
        detail = ledger.detail(rid, "T1", "hybrid_rerank")
        assert [c["index"] for c in detail["claims"]] == [1, 3]
        assert detail["claims"][1]["citations"] == []
        assert detail["sources"][0]["answer"] == "历史原文，保留完整条件。"
        assert detail["dataset_version"] == ("pet300-v2" if modern else "pet300-v1")
        assert detail["model"] == "历史模型" and "query" in detail
        assert "保证明天到账" in detail["answer"]


def test_reviews_are_independent_persistent_and_do_not_change_scores(ledger_store):
    store, ledger = ledger_store, ClaimLedger(ledger_store)
    original = deepcopy(store.get_result("new", "T1", "hybrid_rerank"))
    snapshot = deepcopy(store.get_run("new"))
    store.set_ledger("new", "T1", "旧整题处置", "保留")
    ledger.save("new", "T1", "hybrid_rerank", 1, "false_positive", "人工核对另有证据")
    ledger.save("new", "T1", "hybrid_rerank", 3, "confirmed", "确认没有赠品条款")
    saved = ClaimLedger(RunStorage(store.root)).detail("new", "T1", "hybrid_rerank")
    assert saved["reviewed_count"] == 2
    assert [c["review"]["status"] for c in saved["claims"]] == ["false_positive", "confirmed"]
    assert all(c["review"]["updated_at"] for c in saved["claims"])
    assert all(c["review"]["status"] == "pending" for c in ledger.detail("old", "T1", "hybrid_rerank")["claims"])
    assert store.get_result("old", "T1", "bm25")["status"] == "completed"
    assert store.get_result("new", "T1", "hybrid_rerank") == original
    assert store.get_run("new") == snapshot
    assert store.ledger_state("new")["T1"]["disposition"] == "旧整题处置"
    for status in ("uncertain", "pending"):
        ledger.save("new", "T1", "hybrid_rerank", 1, status, "可以修改结论")
        assert ledger.detail("new", "T1", "hybrid_rerank")["claims"][0]["review"]["status"] == status
    assert ledger.listing("new", "confirmed")["total"] == 1
    assert ledger.listing("new", "all")["counts"]["pending"] == 1


def test_pagination_counts_cases_not_claims_and_status_filter(ledger_store):
    store = ledger_store
    for index in range(24):
        store.save_result("new", result_record(case_id=f"N{index:02}"))
    ledger = ClaimLedger(store)
    first, second = ledger.listing("new"), ledger.listing("new", page=2)
    assert first["total"] == 25 and first["pages"] == 2
    assert len(first["items"]) == 20 and len(second["items"]) == 5
    assert first["counts"]["pending"] == 50
    assert not {i["case_id"] for i in first["items"]} & {i["case_id"] for i in second["items"]}
    assert ledger.listing("new", page=99)["items"] == []
    assert ledger.listing("new", "confirmed")["total"] == 0


def test_empty_missing_evidence_and_long_text(tmp_path):
    empty = ClaimLedger(RunStorage(tmp_path / "empty")).listing()
    assert empty["items"] == [] and empty["scope_total"] == empty["counts"]["all"] == 0
    result = result_record()
    result["generation"]["sources"] = []
    result["generation"]["answer"] = "完整答案\n" * 4000
    record = case_record(run_record("r"), result)
    assert record["sources"] == [] and record["answer"] == result["generation"]["answer"]
    result["judgment"]["claims"] = []
    assert case_record(run_record("r"), result) is None
    result["judgment"]["claims"] = [{"text": "文本布尔值", "supported": "false"}]
    assert case_record(run_record("r"), result) is None


@pytest.mark.parametrize("case_id,strategy,index", [("missing", "hybrid_rerank", 1), ("T1", "missing", 1),
                                                    ("T1", "hybrid_rerank", 0), ("T1", "hybrid_rerank", 99),
                                                    ("failed", "hybrid_rerank", 1)])
def test_only_judge_flagged_completed_claims_can_be_reviewed(ledger_store, case_id, strategy, index):
    with pytest.raises(KeyError):
        ClaimLedger(ledger_store).save("new", case_id, strategy, index, "confirmed", "备注")
    assert ledger_store.claim_reviews("new") == []


def test_api_validation_exports_and_no_score_changes(make_app, ledger_store, monkeypatch):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, ledger_store.root, lambda: [small_case()], FakeEngine, no_retrieval)
    app.state.rag_eval = manager
    monkeypatch.setattr(manager, "_launch", lambda *args: pytest.fail("台账不得启动模型评估"))
    with TestClient(app) as client:
        before = client.get('/api/rag-eval/runs/new/report').json()
        assert client.get('/rag-ledger.js').status_code == 200
        assert client.get('/api/rag-eval/ledger?run_id=new').json()["total"] == 1
        assert client.get('/api/rag-eval/ledger').status_code == 422
        for url in ('/ledger?run_id=new&status=bad', '/ledger?run_id=new&page=0'):
            assert client.get('/api/rag-eval' + url).status_code == 422
        for url in ('/ledger?run_id=missing', '/runs/missing/ledger/T1/hybrid_rerank', '/runs/new/ledger/missing/hybrid_rerank'):
            assert client.get('/api/rag-eval' + url).status_code == 404
        base = '/api/rag-eval/runs/new/ledger/T1/hybrid_rerank/claims/'
        for index in (0, 2, 99):
            assert client.put(base + str(index), json={"status": "confirmed"}).status_code == 404
        assert client.put(base + '-1', json={"status": "confirmed"}).status_code == 422
        assert client.put(base + '1', json={"status": "bad"}).status_code == 422
        assert client.put(base + '1', json={"status": "confirmed", "note": "长" * 4001}).status_code == 422
        response = client.put(base + '1', json={"status": "confirmed", "note": "人工确认"})
        assert response.status_code == 200 and response.json()["counts"]["confirmed"] == 1
        assert client.get('/api/rag-eval/runs/new/report').json() == before
        exported = client.get('/api/rag-eval/runs/new/export').json()
        assert exported["claim_reviews"][0]["claim_index"] == 1
        assert exported["claim_reviews"][0]["note"] == "人工确认"
        md = client.get('/api/rag-eval/runs/new/export?format=markdown').text
        assert "编造个案台账" in md and "确认编造" in md and "人工确认" in md
        assert "陈述 2：保证明天到账" in md
        assert "陈述 4：赠送额外商品" in md
        assert "涉及题目数（按运行计）：1" in md
        assert "裁判标记陈述数：2" in md and "人工确认编造数：1" in md


@pytest.mark.parametrize("strategy", ["dense", "bm25", "hybrid"])
def test_other_strategies_are_excluded_without_deleting_history(ledger_store, strategy):
    store, ledger = ledger_store, ClaimLedger(ledger_store)
    original = deepcopy(store.get_result("old", "T1", strategy))
    store.save_claim_review("old", "T1", strategy, 1, "confirmed", "保留此前的人工结论")
    assert case_record(store.get_run("old"), original) is None
    assert all(r["strategy"] == "hybrid_rerank" for r in ledger.listing(status="all")["items"])
    assert ledger.listing("old")["counts"]["all"] == 2
    with pytest.raises(KeyError):
        ledger.detail("old", "T1", strategy)
    with pytest.raises(KeyError):
        ledger.save("old", "T1", strategy, 1, "pending", "不能从台账修改其他策略")
    assert store.get_result("old", "T1", strategy) == original
    assert store.claim_reviews("old")[0]["note"] == "保留此前的人工结论"


def test_other_strategy_endpoints_and_ledger_exports_are_filtered(make_app, ledger_store):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, ledger_store.root)
    app.state.rag_eval = manager
    ledger_store.save_claim_review("old", "T1", "dense", 1, "confirmed", "其他策略历史备注")
    ledger_store.save_claim_review("old", "T1", "hybrid_rerank", 1, "confirmed", "混合重排的备注")
    with TestClient(app) as client:
        for strategy in ("dense", "bm25", "hybrid"):
            base = f'/api/rag-eval/runs/old/ledger/T1/{strategy}'
            assert client.get(base).status_code == 404
            assert client.put(base + '/claims/1', json={"status": "confirmed"}).status_code == 404
        export = client.get('/api/rag-eval/runs/old/export').json()
        assert len(export["results"]) == 4
        assert [r["strategy"] for r in export["claim_reviews"]] == ["hybrid_rerank"]
        md = client.get('/api/rag-eval/runs/old/export?format=markdown').text.split('## 编造个案台账', 1)[1]
        assert "混合 + 重排" in md and "混合重排的备注" in md
        assert "其他策略历史备注" not in md
        assert "纯向量" not in md and "纯 BM25" not in md and "混合 RRF" not in md


def test_false_positive_filter_and_confirmation_counts_keep_original_indices(ledger_store):
    ledger = ClaimLedger(ledger_store)
    original = deepcopy(ledger_store.get_result('new', 'T1', 'hybrid_rerank'))
    ledger.save('new', 'T1', 'hybrid_rerank', 1, 'false_positive', '属于权限说明')
    assert ledger.listing('new')['total'] == 1
    ledger.save('new', 'T1', 'hybrid_rerank', 3, 'false_positive', '属于一般建议')
    data = ledger.listing('new')
    assert data['total'] == 0 and data['scope_total'] == 1
    assert data['counts']['all'] == data['counts']['false_positive'] == 2
    assert data['counts']['confirmed'] == 0
    assert [c['index'] for c in ledger.detail('new', 'T1', 'hybrid_rerank')['claims']] == [1, 3]
    assert ledger.listing('new', 'all')['total'] == 1
    ledger.save('new', 'T1', 'hybrid_rerank', 3, 'confirmed', '重新核对后确认')
    assert ledger.listing('new')['counts']['confirmed'] == 1
    assert ledger_store.get_result('new', 'T1', 'hybrid_rerank') == original
