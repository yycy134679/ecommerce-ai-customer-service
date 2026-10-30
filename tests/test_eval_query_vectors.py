import asyncio
from types import SimpleNamespace

import pytest

from app.rag_eval.engine import EvaluationEngine, FixedEmbeddings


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
