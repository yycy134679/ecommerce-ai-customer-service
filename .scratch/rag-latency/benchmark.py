"""十题阶段计时：重排先测；回答阶段待确认可关闭思考的接口。"""
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import load_settings
from app.db.database import Database
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.understanding import QueryUnderstanding
from app.knowledge.vector_store import MilvusVectorStore
from app.model import build_chat_model, build_embedding_model, build_reranker_model
from app.rag_eval.data import load_dataset

ROOT = Path(__file__).resolve().parent
IDS = ['A1','A2','A4','B1','B5','B14','C17','C35','E19','E23']

class TimedReranker:
    def __init__(self, delegate):
        self.delegate = delegate
        self.calls = []
    def rank(self, query, documents):
        start = time.perf_counter()
        try:
            result = self.delegate.rank(query, documents)
            self.calls.append({'seconds':time.perf_counter()-start,'documents':len(documents),'returned':len(result)})
            return result
        except Exception as exc:
            self.calls.append({'seconds':time.perf_counter()-start,'documents':len(documents),'error':type(exc).__name__})
            raise

def main():
    settings = load_settings()
    reranker = TimedReranker(build_reranker_model(settings))
    kb = KnowledgeBase(Database(settings.database_url),
        MilvusVectorStore(settings.milvus_uri,settings.milvus_collection,hybrid=True),
        build_embedding_model(settings),top_k=10,strategy='hybrid_rerank',reranker=reranker,
        understanding=QueryUnderstanding(build_chat_model(settings),settings.structured_output_method),
        rerank_min_score=settings.rerank_min_score)
    cases = {c['id']:c for c in load_dataset()}
    output = {'created_at':datetime.now(timezone.utc).isoformat(),'rerank_model':settings.rerank_model,
        'answer_model':settings.llm_model,'collection':settings.milvus_collection,
        'mode':'串行，每题一次，不额外预热，包含网络和服务端等待，不含查询理解/嵌入/召回',
        'answer_status':'等待支持关闭思考的接口确认','results':[]}
    for item_id in IDS:
        case=cases[item_id]; start=time.perf_counter(); before=len(reranker.calls)
        row={'id':item_id,'query':case['query']}
        try:
            hits=kb.search_with_scores(case['query'])
            row.update(status='completed',retrieval_seconds=time.perf_counter()-start,
                rerank_calls=reranker.calls[before:],sources=[{**h,'citation':i+1} for i,h in enumerate(hits) if h['eligible']])
        except Exception as exc:
            row.update(status='failed',error=type(exc).__name__,rerank_calls=reranker.calls[before:])
        output['results'].append(row)
        (ROOT/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
        print(item_id,row['status'],row['rerank_calls'],flush=True)
    values=[c['seconds'] for r in output['results'] for c in r['rerank_calls'] if 'error' not in c]
    if values:
        output['rerank_summary']={'n':len(values),'mean':statistics.mean(values),'median':statistics.median(values),
            'min':min(values),'max':max(values),'p90_nearest_rank':sorted(values)[int(.9*len(values)+.999)-1]}
    (ROOT/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
    print(output.get('rerank_summary'),flush=True)

if __name__=='__main__': main()
