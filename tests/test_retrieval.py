from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.db.models import KnowledgeChunk
from app.knowledge.errors import KnowledgeUnavailable
from app.knowledge.retrieval import KnowledgeBase, split_clauses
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
    assert "查询店铺知识库中的政策、商品技术参数和常见问题" in schema["description"]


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


def test_split_clauses_uses_project_punctuation_and_keeps_short_questions_whole():
    assert split_clauses("退款多久到账，发票怎么开？") == ["退款多久到账", "发票怎么开"]
    assert split_clauses("运费怎么算;会员免运费能抵吗。") == ["运费怎么算", "会员免运费能抵吗"]
    assert split_clauses("退款政策") == ["退款政策"]
    assert split_clauses("怎么办，为什么") == ["怎么办，为什么"]


@pytest.mark.parametrize("strategy", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_multi_clause_search_round_robins_each_strategy_and_keeps_category(make_app, strategy):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [
            dict(category="运费", questions="基础运费", answer="未满 99 元收 6 元。", section_path="运费 > 基础"),
            dict(category="运费", questions="会员免运费", answer="会员每月免一次。", section_path="运费 > 会员"),
            dict(category="运费", questions="偏远地区", answer="偏远地区另算。", section_path="运费 > 偏远"),
            dict(category="运费", questions="发货时效", answer="48 小时内发货。", section_path="运费 > 时效"),
        ],
    )

    class Store:
        def __init__(self):
            self.calls = []

        def retrieve(self, vector, text, strategy, limit=50, category=None):
            self.calls.append((text, strategy, limit, category))
            if text == "退款怎么算":
                return [(ids[0], 0.9), (ids[1], 0.8)]
            return [(ids[2], 0.7), (ids[3], 0.6)]

    class Reranker:
        def __init__(self):
            self.calls = []

        def rank(self, query, documents):
            self.calls.append(query)
            return [(index, 0.9 - index * 0.1) for index in range(len(documents))]

    store = Store()
    reranker = Reranker() if strategy == "hybrid_rerank" else None
    kb = KnowledgeBase(
        app.state.database, store, app.state.embeddings,
        top_k=4, min_score=0.0, strategy=strategy, reranker=reranker,
        rerank_top_k=4,
    )
    report = kb.search_with_diagnostics("退款怎么算，会员免运费能抵吗", category="运费")

    assert [call[0] for call in store.calls] == ["退款怎么算", "会员免运费能抵吗"]
    assert all(call[1] == strategy and call[3] == "运费" for call in store.calls)
    assert [item["id"] for item in report["results"]] == [ids[0], ids[2], ids[1], ids[3]]
    assert [item["rank"] for item in report["results"]] == [1, 2, 3, 4]
    clauses = report["diagnostics"]["clauses"]
    assert [clause["query"] for clause in clauses] == ["退款怎么算", "会员免运费能抵吗"]
    assert all(clause["eligible"] for clause in clauses)
    if strategy == "hybrid_rerank":
        assert reranker.calls == ["退款怎么算", "会员免运费能抵吗"]
        assert report["diagnostics"]["rerank_query"] == "退款怎么算\n会员免运费能抵吗"
        assert report["diagnostics"]["rerank_queries"] == ["退款怎么算", "会员免运费能抵吗"]
        assert [clause["best_score"] for clause in clauses] == [0.9, 0.9]
        assert report["diagnostics"]["best_score"] == 0.9
        assert report["diagnostics"]["batch_eligible"] is True
    else:
        assert report["diagnostics"]["rerank_queries"] is None
        assert [clause["best_score"] for clause in clauses] == [0.9, 0.7]
        assert report["diagnostics"]["best_score"] is None


def test_multi_clause_search_deduplicates_and_moves_repeated_section_to_tail(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [
            dict(category="退款", questions="退款条件", answer="未发货可退。", section_path="退款 > 条件"),
            dict(category="退款", questions="退款流程", answer="提交申请后审核。", section_path="退款 > 条件"),
            dict(category="运费", questions="退货运费", answer="无理由退货运费自理。", section_path="运费 > 承担"),
        ],
    )

    class Store:
        def retrieve(self, vector, text, strategy, limit=50, category=None):
            if text == "退款怎么申请":
                return [(ids[0], 0.9), (ids[1], 0.8)]
            return [(ids[0], 0.7), (ids[2], 0.6)]

    class Reranker:
        def rank(self, query, documents):
            return [(index, 0.9 - index * 0.1) for index in range(len(documents))]

    kb = KnowledgeBase(
        app.state.database, Store(), app.state.embeddings,
        strategy="hybrid_rerank", reranker=Reranker(), top_k=4, rerank_top_k=4,
    )
    results = kb.search_with_scores("退款怎么申请，退货运费谁承担")

    assert [item["id"] for item in results] == [ids[0], ids[2], ids[1]]
    assert len({item["id"] for item in results}) == 3


def test_multi_clause_search_falls_back_to_original_when_normalized_is_one_clause(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [
            dict(category="退款", questions="退款条件", answer="未发货可退。", section_path="退款 > 条件"),
            dict(category="运费", questions="运费规则", answer="未满 99 元收 6 元。", section_path="运费 > 规则"),
        ],
    )

    class Store:
        def __init__(self):
            self.calls = []

        def retrieve(self, vector, text, strategy, limit=50, category=None):
            self.calls.append(text)
            return [(ids[0], 0.9)] if text == "退款怎么算" else [(ids[1], 0.8)]

    class Understanding:
        def rewrite_with_plan(self, question):
            return "退款和运费处理", question + "\n退款和运费处理", None

    store = Store()
    kb = KnowledgeBase(
        app.state.database, store, app.state.embeddings,
        strategy="dense", top_k=2, min_score=0.0, understanding=Understanding(),
    )
    report = kb.search_with_diagnostics("退款怎么算，运费怎么算")

    assert store.calls == ["退款怎么算", "运费怎么算"]
    assert report["diagnostics"]["normalized_query"] == "退款和运费处理"
    assert [item["id"] for item in report["results"]] == [ids[0], ids[1]]


def test_multi_query_refund_reranks_each_query_and_keeps_highest_chunk_score(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [
            dict(category="退款", questions="仅退款条件", answer="未发货可直接退。", section_path="退款 > 仅退款"),
            dict(category="退款", questions="退款审核", answer="提交后 1 个工作日审核。", section_path="退款 > 审核"),
            dict(category="退款", questions="退款流程", answer="审核通过后原路退回。", section_path="退款 > 流程"),
        ],
    )

    class Store:
        def __init__(self):
            self.calls = []

        def retrieve(self, vector, text, strategy, limit=50, category=None):
            self.calls.append((text, category))
            if text == "订单 1003 能退吗":
                return [(ids[0], 0.03), (ids[1], 0.02)]
            if text == "退款条件":
                return [(ids[1], 0.04), (ids[2], 0.03)]
            return [(ids[2], 0.05)]

    class Reranker:
        def __init__(self):
            self.calls = []

        def rank(self, query, documents):
            self.calls.append(query)
            scores = {
                "订单 1003 能退吗": [0.05, 0.7],
                "退款条件": [0.95, 0.3],
                "退款流程": [0.8],
            }
            return list(enumerate(scores[query]))

    store, reranker = Store(), Reranker()
    kb = KnowledgeBase(
        app.state.database, store, app.state.embeddings,
        strategy="hybrid_rerank", reranker=reranker, top_k=5, rerank_top_k=5,
    )
    report = kb.search_multi_with_diagnostics(
        "订单 1003 能退吗", ["退款条件", "退款流程"], category="退款"
    )

    assert reranker.calls == ["订单 1003 能退吗", "退款条件", "退款流程"]
    assert all(call[1] == "退款" for call in store.calls)
    assert [item["id"] for item in report["results"]] == [ids[1], ids[2], ids[0]]
    assert [item["score"] for item in report["results"]] == [0.95, 0.8, 0.05]
    assert [item["eligible"] for item in report["results"]] == [True, True, False]
    assert report["diagnostics"]["best_score"] == 0.95
    assert report["diagnostics"]["candidate_min_score"] == pytest.approx(0.095)
    assert report["diagnostics"]["batch_eligible"] is True
    assert report["diagnostics"]["rerank_query"] == "订单 1003 能退吗\n退款条件"
    assert report["diagnostics"]["rerank_queries"] == ["订单 1003 能退吗", "退款条件", "退款流程"]


def test_multi_clause_diagnostics_mark_each_clause_best_and_eligibility(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [
            dict(category="退款", questions="退款条件", answer="未发货可退。", section_path="退款 > 条件"),
            dict(category="退款", questions="退款流程", answer="审核后原路退回。", section_path="退款 > 流程"),
            dict(category="运费", questions="运费规则", answer="未满 99 元收 6 元。", section_path="运费 > 规则"),
            dict(category="运费", questions="会员运费", answer="会员每月免一次。", section_path="运费 > 会员"),
        ],
    )

    class Store:
        def retrieve(self, vector, text, strategy, limit=50, category=None):
            if text == "退款怎么算":
                return [(ids[0], 0.9), (ids[1], 0.8)]
            return [(ids[2], 0.04), (ids[3], 0.01)]

    class Reranker:
        def rank(self, query, documents):
            if query == "退款怎么算":
                return [(0, 0.9), (1, 0.8)]
            return [(0, 0.04), (1, 0.01)]

    kb = KnowledgeBase(
        app.state.database, Store(), app.state.embeddings,
        strategy="hybrid_rerank", reranker=Reranker(), top_k=4, rerank_top_k=4,
        rerank_min_score=0.05,
    )
    report = kb.search_with_diagnostics("退款怎么算，运费怎么算")

    clauses = report["diagnostics"]["clauses"]
    assert [clause["eligible"] for clause in clauses] == [True, False]
    assert [clause["best_score"] for clause in clauses] == [0.9, 0.04]
    assert report["diagnostics"]["batch_eligible"] is True
    assert report["diagnostics"]["best_score"] == 0.9
    assert [item["id"] for item in report["results"]] == [ids[0], ids[2], ids[1], ids[3]]
    assert [item["eligible"] for item in report["results"]] == [True, False, True, False]


def test_single_query_diagnostics_name_the_actual_rerank_query(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(
        app,
        [dict(category="运费", questions="运费规则", answer="未满 99 元收 6 元。", section_path="运费 > 规则")],
    )

    class Store:
        def retrieve(self, vector, text, strategy, limit=50, category=None):
            return [(ids[0], 0.03)]

    class Reranker:
        def rank(self, query, documents):
            return [(0, 0.9)]

    kb = KnowledgeBase(
        app.state.database, Store(), app.state.embeddings,
        strategy="hybrid_rerank", reranker=Reranker(),
    )
    report = kb.search_with_diagnostics("邮费是多少")

    assert report["diagnostics"]["rerank_query"] == "邮费是多少"
    assert report["diagnostics"]["rerank_queries"] == ["邮费是多少"]
    assert "clauses" not in report["diagnostics"]
