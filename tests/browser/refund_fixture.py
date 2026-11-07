"""退款浏览器验收：真实应用和图，假模型、临时 SQLite 与内存检索。"""
import socket
import tempfile
from pathlib import Path

import uvicorn
from sqlalchemy import select

from app.config import Settings
from app.db.base import Base
from app.db.models import Ticket
from app.factory import create_app
from app.knowledge.retrieval import KnowledgeBase
from app.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import FakeChatModel, FakeEmbeddings
from tests.helpers import index_chunks

root = Path(tempfile.mkdtemp(prefix='customer-service-refund-browser-'))
settings = Settings(
    _env_file=None, llm_base_url='http://upstream.invalid/v1', llm_api_key='test-key',
    llm_model='test-model', model_context_window=128000, embedding_api_key='test-key',
    intent_backend='chat', intent_model='',
    database_url=f'sqlite+pysqlite:///{root}/business.sqlite', checkpoint_path=root / 'checkpoints.sqlite',
    retrieval_strategy='dense', retrieval_min_score=-1,
    evidence_selfcheck=True,
)
model = FakeChatModel(
    coreference_queue=[{'resolved_query': '我要退款', 'order_id': None, 'about_specific_order': True}],
    structured_queue=[
        {'intent': '退款退货', 'confidence': .99},
        {
            'outcome': 'complete',
            'reason': '政策与订单条件齐全',
            'missing': [],
            'source_ids': [1],
            'refund_eligibility_confirmed': True,
            'eligibility_source_id': 1,
            'eligibility_quote': '自签收之日起 7 天内',
        },
    ],
    turns=[
        {'tool_calls': [{'name': 'suggest_actions', 'args': {'actions': ['refund_form']}, 'id': 'apply'}]},
        {'text': '已签收且条件满足时可以申请退款。[1]'},
    ],
)
app = create_app(settings, chat_model=model, intent_model=model, summary_model=FakeChatModel(fail=True))
Base.metadata.create_all(app.state.database.engine)
app.state.vector_store = InMemoryVectorStore()
app.state.embeddings = FakeEmbeddings()
app.state.knowledge = KnowledgeBase(app.state.database, app.state.vector_store, app.state.embeddings, min_score=-1)
index_chunks(app, [dict(
    category='退款政策',
    questions='已签收订单如何退款',
    answer=(
        '自签收之日起 7 天内，商品完好且不影响二次销售可以申请退款；'
        '定制类、生鲜类商品除外；猫砂等消耗品不支持退货。'
    ),
)])

original_stream_turn = app.state.agent_runtime.stream_turn


async def stream_turn(conversation_id, message):
    """浏览器验收使用顾客 b 的已签收订单 9995；聊天接口默认顾客为 guest。"""
    async for event in original_stream_turn(conversation_id, message, customer_id='b'):
        yield event


app.state.agent_runtime.stream_turn = stream_turn


@app.get('/__test__/tickets')
def tickets():
    with app.state.database.session() as session:
        return [{'ticket_no': row.ticket_no, 'order_id': row.order_id, 'ticket_type': row.ticket_type,
                 'description': row.description} for row in session.scalars(select(Ticket))]


if __name__ == '__main__':
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    print(f'REFUND_URL=http://127.0.0.1:{sock.getsockname()[1]}', flush=True)
    uvicorn.Server(uvicorn.Config(app, log_level='error')).run(sockets=[sock])
