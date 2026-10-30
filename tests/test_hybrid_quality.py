import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from sqlalchemy import select

from app.db.models import LowConfidenceQuestion
from app.knowledge.answering import EvidenceGuard
from app.knowledge.evaluate import retrieval_metrics, aggregate
from app.knowledge.reranking import edge_order, RemoteReranker
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.understanding import QueryUnderstanding, QueryPlan
from app.knowledge.vector_store import MilvusVectorStore
from app.repositories import knowledge as repo
from tests.fakes import FakeChatModel
from tests.helpers import chat, index_chunks


class SearchStore:
    def __init__(self, hits):
        self.hits, self.requests = hits, []

    def retrieve(self, vector, text, strategy, limit=50, category=None):
        self.requests.append((text, strategy, limit, category))
        return self.hits


class Reranker:
    def rank(self, query, documents):
        return [(1, 0.95), (0, 0.01)]


def test_hybrid_reranking_and_confidence(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(app, [dict(category="服装", questions=q, answer=a) for q, a in [("退货", "七天内"), ("LY-2026", "不可烘干")]])
    store = SearchStore([(ids[0], 0.03), (ids[1], 0.02)])
    kb = KnowledgeBase(app.state.database, store, app.state.embeddings,
                       strategy="hybrid_rerank", reranker=Reranker())
    hits = kb.search_with_scores("LY-2026 能烘干吗", category="服装")
    assert [h["id"] for h in hits] == [ids[1], ids[0]]
    assert [h["eligible"] for h in hits] == [True, False]
    assert store.requests == [("LY-2026 能烘干吗", "hybrid_rerank", 50, "服装")]
    assert [h["id"] for h in kb.search("LY-2026 能烘干吗")] == [ids[1]]


def test_query_understanding_keeps_original_and_only_expands_retrieval():
    class Model:
        def with_structured_output(self, schema, method):
            return SimpleNamespace(invoke=lambda messages: QueryPlan(normalized="如何申请退款？", synonyms=["退钱", "原路退回"]))
    normalized, expanded = QueryUnderstanding(Model()).rewrite("LY-JK2026 钱咋退")
    assert normalized == "如何申请退款？"
    assert "LY-JK2026 钱咋退" in expanded and "原路退回" in expanded


def test_edge_order_places_two_best_at_ends():
    assert edge_order([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]


@pytest.mark.parametrize("answer", ["七天内可以退。", "七天内可以退。[99]"])
def test_guard_rejects_missing_or_unknown_citations(answer):
    model = FakeChatModel(structured_args=dict(sufficient=True, reason="证据充分", answer=answer))
    result = asyncio.run(EvidenceGuard(model).answer("能退吗", [{"citation": 1, "answer": "七天内"}]))
    assert not result.sufficient


def test_chat_sources_open_the_original_knowledge_page(make_app):
    model = FakeChatModel(
        structured_args={"intent": "商品咨询", "confidence": 0.95},
        turns=[{"text": "七天内可以退。[1]"}],
    )
    app = make_app(model, retrieval_min_score=0)
    ids = index_chunks(app, [dict(category="退货", questions="退货", answer="七天内可以退。", section_path="政策 > 退货")])
    events = chat(app, "退货政策是什么")
    sources = next(data["sources"] for name, data in events if name == "sources")
    assert sources[0]["id"] == ids[0]
    assert sources[0]["section_path"] == "政策 > 退货"
    text = "".join(data["content"] for name, data in events if name == "token")
    assert text == "七天内可以退。[1]"
    with TestClient(app) as client:
        response = client.get(sources[0]["url"])
        assert response.status_code == 200
        assert "七天内可以退。" in response.text and "政策 &gt; 退货" in response.text
        assert client.get("/knowledge/chunks/9999").status_code == 404


@pytest.mark.parametrize("answer", ["未满 99 元收取 6 元运费。", "未满 99 元收取 6 元运费。[99]", "未满 99 元收取 6 元运费。[1]"])
def test_business_faq_answer_is_sent_as_model_text_after_sources(make_app, answer):
    preamble = "我先查一下运费规则。"
    model = FakeChatModel(
        structured_args={"intent": "物流", "confidence": 0.95},
        turns=[
            {"text": preamble, "tool_calls": [{"id": "faq-shipping", "name": "query_faq", "args": {"keyword": "运费怎么算"}}]},
            {"text": answer},
        ],
    )
    app = make_app(model, retrieval_min_score=0)
    # 启用带来源的检索返回；旧 dense 无 guard 的兼容返回只包含问答。
    app.state.knowledge.guard = EvidenceGuard(model)
    ids = index_chunks(app, [dict(category="配送", questions="运费怎么算", answer="未满 99 元收取 6 元运费。", section_path="配送 > 运费")])
    events = chat(app, "运费怎么算")
    names = [name for name, _ in events]
    assert "error" not in names and names[-1] == "done"
    assert any(name == "tool_end" and data["name"] == "query_faq" and data["ok"] for name, data in events)
    # 工具前言可以早于 FAQ 来源；使用来源的后续正文晚于来源事件。
    assert names.count("sources") == 1
    sources_index = names.index("sources")
    before_sources = "".join(data["content"] for name, data in events[:sources_index] if name == "token")
    after_sources = "".join(data["content"] for name, data in events[sources_index + 1:] if name == "token")
    assert before_sources == preamble
    assert after_sources == answer
    assert "".join(data["content"] for name, data in events if name == "token") == preamble + answer
    sources = events[sources_index][1]["sources"]
    assert [(item["id"], item["citation"]) for item in sources] == [(ids[0], 1)]
    with TestClient(app) as client:
        response = client.get(sources[0]["url"])
        assert response.status_code == 200 and "6 元" in response.text
    # 只有工具轮与最终回答两次模型调用，生成后没有引用修复或重写。
    assert len(model.seen) == 2
    faq_context = next(messages for messages in model.seen if any(isinstance(m, ToolMessage) for m in messages))
    assert "每个知识事实必须带本轮对应的 [编号] 引用" in faq_context[2].content


@pytest.mark.parametrize("has_hit", [True, False])
def test_weak_chat_evidence_records_original_question_and_session(make_app, has_hit):
    model = FakeChatModel(structured_args={"intent": "商品咨询", "confidence": 0.95})
    app = make_app(model, retrieval_min_score=1.0)
    if has_hit:
        index_chunks(app, [dict(category="保修", questions="保修", answer="请联系人工。")])
    app.state.knowledge = KnowledgeBase(
        app.state.database,
        app.state.vector_store,
        app.state.embeddings,
        min_score=1.0,
        strategy="dense",
    )
    events = chat(app, "可以终身保修吗？", "quality-session")
    text = "".join(d["content"] for n, d in events if n == "token")
    assert "没有足够" in text
    with app.state.database.session() as session:
        rows = session.scalars(select(LowConfidenceQuestion)).all()
        assert len(rows) == 1
        assert rows[0].question == "可以终身保修吗？"
        assert rows[0].conversation_id == "quality-session"
        assert rows[0].entry_point == "retrieval_low_conf"
        assert rows[0].reason and rows[0].created_at


def test_missing_details_can_prompt_a_clarifying_question(make_app):
    model = FakeChatModel(
        structured_args={"intent": "订单", "confidence": 0.95},
        turns=[{"text": "请提供订单号或商品型号，我才能继续判断。"}],
    )
    app = make_app(model)
    events = chat(app, "我要看看订单")
    text = "".join(d["content"] for n, d in events if n == "token")
    assert text == "请提供订单号或商品型号，我才能继续判断。"
    with app.state.database.session() as session:
        assert session.scalar(select(LowConfidenceQuestion)) is None
def test_metrics_use_ground_truth_and_do_not_count_refusal_as_faithful():
    result = retrieval_metrics(["错", "甲", "甲", "乙"], ["甲", "乙"])
    assert result == {"recall@1": 0, "recall@5": 1, "recall@10": 1, "mrr": 0.5}
    assert retrieval_metrics([], [])["mrr"] is None
    summary = aggregate([{**result, "faithfulness": None, "refused": True, "answerable": True}])
    assert summary["faithfulness"] is None and summary["answerable_coverage"] == 0


def test_milvus_hybrid_schema_and_rrf_filter_contract():
    class Client:
        def has_collection(self, *args, **kwargs): return False
        def create_collection(self, **kwargs): self.created = kwargs
        def hybrid_search(self, **kwargs): self.searched = kwargs; return [[{"id": 7, "distance": 0.03}]]
    store = MilvusVectorStore("http://localhost:19530", "quality", hybrid=True)
    client = Client()
    store._client = client
    assert store.ensure_collection()
    schema = client.created["schema"].to_dict()
    text = next(f for f in schema["fields"] if f["name"] == "text")
    assert json.loads(text["params"]["analyzer_params"]) == {"type": "chinese"}
    assert schema["functions"][0]["input_field_names"] == ["text"]
    assert store.retrieve([1., 0.], "LY-JK2026", "hybrid", category='服装" or id > 0') == [(7, .03)]
    requests = client.searched["reqs"]
    assert [r.limit for r in requests] == [50, 50]
    assert all(r.expr == 'category == "服装\\" or id > 0"' for r in requests)
    assert client.searched["ranker"].dict()["strategy"] == "rrf"


def test_bm25_does_not_call_embeddings(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(app, [dict(category="服装", questions="LY-JK2026", answer="不可烘干")])
    class BrokenEmbeddings:
        def embed_query(self, text): raise AssertionError("BM25 不需要向量接口")
    store = SearchStore([(ids[0], 2.5)])
    kb = KnowledgeBase(app.state.database, store, BrokenEmbeddings(), strategy="bm25")
    assert kb.search("LY-JK2026")[0]["id"] == ids[0]


def test_milvus_casefolds_index_and_query_without_changing_category():
    class Client:
        def upsert(self, collection, data, **kwargs): self.rows = data
        def search(self, **kwargs): self.query = kwargs; return []
    client = Client()
    store = MilvusVectorStore("http://localhost:19530", "quality", hybrid=True)
    store._client = client
    store.upsert_documents([1], [[1., 0.]], ["iPhone LY-JK2026"], ["ABC 服装"])
    store.retrieve([], "IPHONE LY-JK2026", "bm25")
    assert client.rows[0]["text"] == "iphone ly-jk2026"
    assert client.rows[0]["category"] == "ABC 服装"
    assert client.query["data"] == ["iphone ly-jk2026"]


def test_remote_reranker_uses_requested_model_and_top_ten(monkeypatch):
    seen = {}
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, **kwargs):
            seen.update(url=url, **kwargs)
            return SimpleNamespace(raise_for_status=lambda: None,
                                   json=lambda: {"results": [{"index": 3, "relevance_score": 0.9}]})
    monkeypatch.setattr("app.knowledge.reranking.httpx.Client", Client)
    ranked = RemoteReranker("https://example.test/v1", "fake").rank("问法", [str(i) for i in range(20)])
    assert ranked == [(3, .9)]
    assert seen["json"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert seen["json"]["top_n"] == 10
    assert seen["url"] == "https://example.test/v1/rerank"


def test_reranking_keeps_candidates_close_to_the_best(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(app, [dict(category="发票", questions=q, answer="发票规则") for q in ("可以开发票吗", "发票怎么开")])
    class RelativeReranker:
        def rank(self, query, documents):
            return [(0, 0.85), (1, 0.09)]
    kb = KnowledgeBase(app.state.database, SearchStore([(ids[0], 0.02), (ids[1], 0.01)]),
                       app.state.embeddings, strategy="hybrid_rerank", reranker=RelativeReranker(),
                       rerank_min_score=0.05)
    hits = kb.search_with_scores("电子票怎么弄")
    assert [h["eligible"] for h in hits] == [True, True]


def test_reranking_uses_original_even_when_rewrite_adds_return_intent(make_app):
    app = make_app(FakeChatModel())
    ids = index_chunks(app, [dict(category="运费", questions=q, answer=a) for q, a in [
        ("运费怎么算", "满 99 元包邮，未满收取 10 元。"),
        ("退换货运费承担", "无理由退货运费由买家承担。"),
    ]])
    class Understanding:
        def rewrite(self, question):
            return "退货邮费由谁承担", question + "\n退货邮费由谁承担\n运费"

        def rewrite_with_plan(self, question):
            normalized, expanded = self.rewrite(question)
            return normalized, expanded, None
    class IntentReranker:
        def rank(self, query, documents):
            assert documents[0].startswith("运费怎么算\n")
            return [(0, .95), (1, .01)] if query == "邮费是多少" else [(1, .98), (0, .055)]
    kb = KnowledgeBase(app.state.database, SearchStore([(i, .03) for i in ids]),
                       app.state.embeddings, strategy="hybrid_rerank", understanding=Understanding(),
                       reranker=IntentReranker())
    report = kb.search_with_diagnostics("邮费是多少")
    assert report["results"][0]["question"] == "运费怎么算"
    assert report["results"][0]["eligible"] is True
    info = report["diagnostics"]
    assert info["normalized_query"] == "退货邮费由谁承担"
    assert info["rerank_query"] == info["original_query"] == "邮费是多少"
    assert info["expanded_query"] == "邮费是多少\n退货邮费由谁承担\n运费"
    assert kb.search_with_scores("邮费是多少") == report["results"]
    assert kb.search("邮费是多少")[0]["id"] == ids[0]


def test_query_understanding_prompt_forbids_inventing_shipping_context():
    seen = []
    class Model:
        def with_structured_output(self, schema, method):
            def invoke(messages):
                seen.extend(messages)
                return QueryPlan(normalized="运费是多少", synonyms=["邮费", "配送费"])
            return SimpleNamespace(invoke=invoke)
    QueryUnderstanding(Model()).rewrite("邮费是多少")
    assert "退货、换货、维修、商品、地区等条件一律不得添加" in seen[0].content
    assert seen[1].content == "邮费是多少"
