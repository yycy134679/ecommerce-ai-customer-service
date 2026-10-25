from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.db.models import KnowledgeChunk
from app.knowledge.errors import KnowledgeUnavailable
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.text import content_hash
from app.routes import get_knowledge_dep
from app.tools.business import query_faq
from app.repositories import knowledge as repo
from tests.fakes import FakeChatModel
from tests.helpers import chat, index_chunks


class FixedEmbeddings(Embeddings):
    def __init__(self, vector: list[float], fail: bool = False) -> None:
        self.vector = vector
        self.fail = fail

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding down")
        return [list(self.vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail:
            raise RuntimeError("embedding down")
        return list(self.vector)


class BrokenKnowledge:
    def search(self, keyword: str) -> list[dict[str, str]]:
        raise KnowledgeUnavailable("vector store down")


def insert_chunk(app, questions: str, answer: str, category: str) -> int:
    with app.state.database.session() as session:
        row = KnowledgeChunk(
            category=category,
            questions=questions,
            answer=answer,
            content_hash=content_hash(category, questions, answer),
            section_path=category,
            content_type="faq",
            is_key_clause=False,
            vectorize_status="pending",
        )
        session.add(row)
        session.commit()
        return row.id


def test_query_faq_accepts_full_question_and_optional_category():
    schema = convert_to_openai_tool(query_faq)["function"]
    assert schema["name"] == "query_faq"
    assert set(schema["parameters"]["properties"]) == {"keyword", "category"}
    assert "按关键词查询店铺常见问题" in schema["description"]


def test_retrieval_keeps_similarity_order_and_first_line_question(make_app):
    app = make_app(FakeChatModel())
    first_id = insert_chunk(
        app, "退款多久到账？\n钱什么时候退回来？", "1 到 3 个工作日。", "退款"
    )
    second_id = insert_chunk(app, "发票怎么开？", "在订单详情页申请。", "发票")
    missing_id = 99999
    app.state.vector_store.upsert(
        [first_id, second_id, missing_id],
        [[1.0, 0.0], [0.8, 0.2], [1.0, 0.0]],
    )
    repo.mark_vectorized(
        app.state.database,
        [(first_id, str(first_id)), (second_id, str(second_id))],
    )
    kb = KnowledgeBase(
        app.state.database,
        app.state.vector_store,
        FixedEmbeddings([1.0, 0.0]),
        top_k=3,
        min_score=0.0,
    )

    results = kb.search("退款")
    assert [item["question"] for item in results] == ["退款多久到账？", "发票怎么开？"]
    assert results[0]["answer"] == "1 到 3 个工作日。"
    assert results[0]["category"] == "退款"


def test_retrieval_filters_low_scores(make_app):
    app = make_app(FakeChatModel())
    chunk_id = insert_chunk(app, "退款多久到账？", "1 到 3 个工作日。", "退款")
    app.state.vector_store.upsert([chunk_id], [[1.0, 0.0]])
    repo.mark_vectorized(app.state.database, [(chunk_id, str(chunk_id))])
    kb = KnowledgeBase(
        app.state.database,
        app.state.vector_store,
        FixedEmbeddings([0.6, 0.8]),
        min_score=0.9,
    )
    assert kb.search("退款") == []


def test_retrieval_skips_missing_and_pending_rows(make_app):
    app = make_app(FakeChatModel())
    done_id = insert_chunk(app, "可以退吗？", "七天内可以退。", "退货")
    pending_id = insert_chunk(app, "运费怎么算？", "满 99 元包邮。", "运费")
    app.state.vector_store.upsert(
        [done_id, pending_id], [[1.0, 0.0], [1.0, 0.0]]
    )
    repo.mark_vectorized(app.state.database, [(done_id, str(done_id))])
    kb = KnowledgeBase(
        app.state.database,
        app.state.vector_store,
        FixedEmbeddings([1.0, 0.0]),
        min_score=0.0,
    )
    results = kb.search("退货")
    assert [item["question"] for item in results] == ["可以退吗？"]


def test_embedding_failure_is_knowledge_unavailable(make_app):
    app = make_app(FakeChatModel())
    kb = KnowledgeBase(
        app.state.database,
        app.state.vector_store,
        FixedEmbeddings([1.0], fail=True),
    )
    with pytest.raises(KnowledgeUnavailable):
        kb.search("退款")


def test_faq_round_with_unavailable_knowledge_retries_and_reports(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {"id": "c1", "name": "query_faq", "args": {"keyword": "退款"}}
                ]
            },
            {"text": "查询服务暂时不可用，请稍后重试。"},
        ]
    )
    app = make_app(model)
    app.state.knowledge = BrokenKnowledge()
    app.dependency_overrides[get_knowledge_dep] = lambda: app.state.knowledge
    events = chat(app, "退款多久到账")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is False
    assert end["attempts"] == 3
    context = "\n".join(message.content for message in model.seen[1])
    assert "系统暂时不可用" in context


def test_vector_faq_end_to_end_hit(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[
            {
                "tool_calls": [
                    {"id": "c1", "name": "query_faq", "args": {"keyword": "退货政策"}}
                ]
            },
            {"text": "签收后 7 天内可以退货。"},
        ]
    )
    app = make_app(model, retrieval_min_score=0.1)
    index_chunks(
        app,
        [
            {
                "category": "商品常见问题 > 退货",
                "questions": "退货政策是什么？",
                "answer": "签收后 7 天内可以退货。",
            }
        ],
    )
    events = chat(app, "退货政策是什么")
    end = next(data for name, data in events if name == "tool_end")
    assert end["ok"] is True
    context = "\n".join(message.content for message in model.seen[1])
    assert "签收后 7 天内可以退货。" in context
