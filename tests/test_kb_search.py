from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.knowledge.errors import KnowledgeUnavailable
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.understanding import QueryPlan
from app.routes import get_knowledge_dep
from tests.fakes import FakeChatModel
from tests.helpers import index_chunks

class BrokenKnowledge:
    top_k = 3
    min_score = 0.55

    def search_with_diagnostics(self, query: str, category=None):
        raise KnowledgeUnavailable("down")


def test_search_returns_rank_score_path_and_filters_low_scores(make_app):
    app = make_app(FakeChatModel(), retrieval_min_score=0.99)
    index_chunks(
        app,
        [
            {
                "category": "退款 > 到账",
                "questions": "退款多久到账？",
                "answer": "通常 1 到 3 个工作日。",
                "section_path": "退款 > 到账",
                "content_type": "faq",
            }
        ],
    )
    app.state.knowledge = KnowledgeBase(
        app.state.database,
        app.state.vector_store,
        app.state.embeddings,
        top_k=3,
        min_score=0.99,
    )
    with TestClient(app) as client:
        response = client.post("/api/kb/search", json={"query": "钱什么时候退回来"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["min_score"] == 0.99
    assert payload["results"]
    result = payload["results"][0]
    assert result["rank"] == 1
    assert result["score"] < 0.99
    assert result["eligible"] is False
    assert result["answer"] == "通常 1 到 3 个工作日。"
    assert result["section_path"] == "退款 > 到账"


def test_eligible_search_contract_matches_query_faq(make_app):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    index_chunks(
        app,
        [
            {
                "category": "退货",
                "questions": "退货政策是什么？",
                "answer": "签收后 7 天内可退。",
            }
        ],
    )
    with TestClient(app) as client:
        response = client.post("/api/kb/search", json={"query": "退货"})
    result = response.json()["results"][0]
    assert result["eligible"] is True
    assert {"question", "answer", "category"} <= result.keys()
    assert set(app.state.knowledge.search("退货")[0]) == {
        "question",
        "answer",
        "category",
    }


def test_search_excludes_pending_and_missing_rows(make_app):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    ids = index_chunks(
        app,
        [{"category": "退货", "questions": "可以退吗？", "answer": "七天内可退。"}],
    )
    app.state.vector_store.upsert([ids[0], 99999], [[1.0, 0.0], [1.0, 0.0]])
    with app.state.database.session() as session:
        from app.db.models import KnowledgeChunk

        row = session.get(KnowledgeChunk, ids[0])
        row.vectorize_status = "pending"
        session.commit()
    with TestClient(app) as client:
        response = client.post("/api/kb/search", json={"query": "退货"})
    assert response.json()["results"] == []


def test_search_unavailable_is_503(make_app):
    app = make_app(FakeChatModel())
    app.state.knowledge = BrokenKnowledge()
    app.dependency_overrides[get_knowledge_dep] = lambda: app.state.knowledge
    with TestClient(app) as client:
        response = client.post("/api/kb/search", json={"query": "退货"})
    assert response.status_code == 503


@pytest.mark.parametrize("scores, expected_floor, batch_ok, eligible", [
    ((.982, .055), .0982, True, [True, False]),
    ((.85, .09), .085, True, [True, True]),
    ((.1, .019), .02, True, [True, False]),
    ((.04, .03), .02, False, [False, False]),
    ((.05, .02), .02, True, [True, True]),
])
def test_search_reports_actual_two_stage_thresholds(make_app, scores, expected_floor, batch_ok, eligible):
    app = make_app(FakeChatModel())
    ids = index_chunks(app, [dict(category="运费", questions=q, answer="规则") for q in ("运费怎么算", "退货运费")])
    class Store:
        def retrieve(self, *args, **kwargs): return [(i, .03) for i in ids]
    class Reranker:
        def rank(self, query, documents): return list(enumerate(scores))
    kb = KnowledgeBase(app.state.database, Store(), app.state.embeddings,
                       strategy="hybrid_rerank", reranker=Reranker())
    app.dependency_overrides[get_knowledge_dep] = lambda: kb
    with TestClient(app) as client:
        payload = client.post("/api/kb/search", json={"query": "邮费是多少"}).json()
    info = payload["diagnostics"]
    assert info["best_score"] == scores[0]
    assert info["batch_min_score"] == payload["min_score"] == .05
    assert info["batch_eligible"] is batch_ok
    assert info["candidate_min_score"] == pytest.approx(expected_floor)
    assert [r["eligible"] for r in payload["results"]] == eligible


@pytest.mark.parametrize("strategy", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_empty_search_has_query_diagnostics_without_reranking(make_app, strategy):
    app = make_app(FakeChatModel())
    class Store:
        def search(self, *args): return []
        def retrieve(self, *args, **kwargs): return []
    kb = KnowledgeBase(app.state.database, Store(), app.state.embeddings, strategy=strategy)
    report = kb.search_with_diagnostics("邮费是多少")
    assert report["results"] == []
    info = report["diagnostics"]
    assert info["original_query"] == info["normalized_query"] == "邮费是多少"
    assert info["best_score"] is info["candidate_min_score"] is info["batch_eligible"] is None
    assert info["rerank_query"] == ("邮费是多少" if strategy == "hybrid_rerank" else None)
    second = kb.search_with_diagnostics("退货邮费")
    assert second["diagnostics"]["original_query"] == "退货邮费"
    assert report["diagnostics"]["original_query"] == "邮费是多少"


def test_search_diagnostics_carry_scope_judgment(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [dict(category="退款", questions="退款多久到账？", answer="1 到 3 个工作日。")],
    )

    class Store:
        def retrieve(self, *args, **kwargs):
            return [(ids[0], 0.03)]

    class Reranker:
        def rank(self, query, documents):
            return [(0, 0.9)]

    class Understanding:
        def rewrite_with_plan(self, question):
            return question, question, QueryPlan(
                normalized=question,
                out_of_scope=True,
                scope_reason="火星殖民地不属于本店售后范围",
            )

    kb = KnowledgeBase(
        app.state.database,
        Store(),
        app.state.embeddings,
        strategy="hybrid_rerank",
        understanding=Understanding(),
        reranker=Reranker(),
    )

    report = kb.search_with_diagnostics("火星殖民地的退款政策是什么？")

    assert report["diagnostics"]["out_of_scope"] is True
    assert "火星殖民地" in report["diagnostics"]["scope_reason"]
