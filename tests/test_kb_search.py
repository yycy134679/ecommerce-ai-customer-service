from __future__ import annotations

from fastapi.testclient import TestClient

from app.knowledge.errors import KnowledgeUnavailable
from app.knowledge.retrieval import KnowledgeBase
from app.routes import get_knowledge_dep
from tests.fakes import FakeChatModel
from tests.helpers import index_chunks

class BrokenKnowledge:
    top_k = 3
    min_score = 0.55

    def search_with_scores(self, query: str):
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
