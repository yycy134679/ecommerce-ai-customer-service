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

root = Path(tempfile.mkdtemp(prefix='mewhelp-refund-browser-'))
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
            'reason': '政策明确说明未发货订单可以申请退款',
            'missing': [],
            'source_ids': [],
            'refund_eligibility_confirmed': True,
            'eligibility_source_id': 1,
            'eligibility_quote': '订单未发货时可以申请退款。',
        },
    ],
    turns=[
        {'tool_calls': [{'name': 'suggest_actions', 'args': {'actions': ['refund_form']}, 'id': 'apply'}]},
        {'text': '这单尚未发货，可申请退款。[1]'},
    ],
)
app = create_app(settings, chat_model=model, intent_model=model, summary_model=FakeChatModel(fail=True))
Base.metadata.create_all(app.state.database.engine)
app.state.vector_store = InMemoryVectorStore()
app.state.embeddings = FakeEmbeddings()
app.state.knowledge = KnowledgeBase(app.state.database, app.state.vector_store, app.state.embeddings, min_score=-1)
index_chunks(app, [dict(category='退款政策', questions='未发货订单如何退款', answer='订单未发货时可以申请退款。')])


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
