import asyncio
from types import SimpleNamespace

import pytest

from app.knowledge.retrieval import KnowledgeBase
from app.rag_eval.engine import EvaluationEngine, FixedEmbeddings, FixedUnderstanding
from tests.fakes import FakeChatModel


def test_evaluation_plan_embeds_each_clause_once_and_uses_matching_vector():
    class Understanding:
        async def arewrite(self, text):
            return '运费怎么算，会员能否免运费', text
    class Embeddings:
        def embed_query(self, text):
            return [len(text), ord(text[0])]
    engine = SimpleNamespace(understanding=Understanding(), embeddings=Embeddings())
    plan = asyncio.run(EvaluationEngine.plan(engine, {'query': '原问题'}))
    assert set(plan['vectors']) == {'运费怎么算，会员能否免运费', '运费怎么算', '会员能否免运费'}
    fixed = FixedEmbeddings(plan['vector'], plan['vectors'])
    assert fixed.embed_query('运费怎么算') != fixed.embed_query('会员能否免运费')
    with pytest.raises(ValueError, match='缺少对应'):
        fixed.embed_query('不存在的片段')
    assert FixedEmbeddings([1]).embed_query('旧计划') == [1]


@pytest.mark.parametrize('strategy', ['dense', 'hybrid', 'hybrid_rerank'])
def test_evaluation_plan_covers_original_clauses_when_rewrite_cannot_split(make_app, strategy):
    # 改写句拆不开时，检索改拆原句；计划必须带上原句子句的向量
    class Understanding:
        async def arewrite(self, text):
            return 'MH-CT30 的高度和层数是多少？', text
    class Embeddings:
        def embed_query(self, text):
            return [float(len(text)), 1.0]
    class Store:
        def __init__(self):
            self.texts = []
        def retrieve(self, vector, text, strategy, limit=50, category=None):
            self.texts.append(text)
            return []
    class Reranker:
        def rank(self, query, documents):
            return []
    engine = SimpleNamespace(understanding=Understanding(), embeddings=Embeddings())
    query = 'MH-CT30 有多高,一共几层'
    plan = asyncio.run(EvaluationEngine.plan(engine, {'query': query}))
    assert set(plan['vectors']) == {'MH-CT30 的高度和层数是多少？', 'MH-CT30 有多高', '一共几层'}
    app = make_app(FakeChatModel())
    store = Store()
    kb = KnowledgeBase(app.state.database, store, FixedEmbeddings(plan['vector'], plan['vectors']),
                       strategy=strategy, understanding=FixedUnderstanding(plan), reranker=Reranker())
    kb.search_with_scores(query)
    assert store.texts == ['MH-CT30 有多高', '一共几层']
