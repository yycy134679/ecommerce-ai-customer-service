import json

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import Conversation, KnowledgeChunk, Message, Ticket
from app.knowledge.text import content_hash
from app.knowledge.vectorize import vectorize_pending
from app.repositories import knowledge as knowledge_repo


def parse_sse(body: str) -> list[tuple[str | None, dict]]:
    events: list[tuple[str | None, dict]] = []
    for block in body.replace("\r\n", "\n").strip().split("\n\n"):
        if not block.strip():
            continue
        name: str | None = None
        data: dict = {}
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = json.loads(line[len("data:") :].strip())
        events.append((name, data))
    return events


def chat(app, message: str, session_id: str | None = None) -> list[tuple[str | None, dict]]:
    payload = {"message": message}
    if session_id is not None:
        payload["session_id"] = session_id
    with TestClient(app) as client:
        response = client.post("/chat/stream", json=payload)
    assert response.status_code == 200, response.text
    return parse_sse(response.text)


def message_rows(app, session_id: str) -> list[tuple[str, str, list[dict], str | None]]:
    with app.state.database.session() as session:
        rows = session.scalars(
            select(Message)
            .where(Message.conversation_id == session_id)
            .order_by(Message.id)
        ).all()
        return [
            (
                row.role,
                row.content,
                list(row.tool_calls or []),
                row.tool_call_id,
            )
            for row in rows
        ]


def conversation_status(app, session_id: str) -> str | None:
    with app.state.database.session() as session:
        row = session.get(Conversation, session_id)
        return row.status if row else None


def ticket_rows(app) -> list[Ticket]:
    with app.state.database.session() as session:
        rows = session.scalars(select(Ticket).order_by(Ticket.ticket_no)).all()
        session.expunge_all()
        return list(rows)


def index_chunks(app, chunks: list[dict]) -> list[int]:
    """写入知识块并完成向量化，返回主键。"""

    with app.state.database.session() as session:
        rows = []
        for chunk in chunks:
            row = KnowledgeChunk(
                category=chunk["category"],
                questions=chunk["questions"],
                answer=chunk["answer"],
                content_hash=content_hash(
                    chunk["category"], chunk["questions"], chunk["answer"]
                ),
                section_path=chunk.get("section_path"),
                content_type=chunk.get("content_type", "faq"),
                is_key_clause=bool(chunk.get("is_key_clause", False)),
                vectorize_status="pending",
            )
            session.add(row)
            rows.append(row)
        session.flush()
        ids = [row.id for row in rows]
        session.commit()
    vectorize_pending(app.state.database, app.state.vector_store, app.state.embeddings)
    return ids


def knowledge_rows(app):
    return knowledge_repo.list_chunk_rows(app.state.database)


def staging_rows(app):
    return knowledge_repo.list_staging(app.state.database)


def add_history(app, session_id: str, messages: list[tuple[str, str]]) -> None:
    with app.state.database.session() as session:
        if session.get(Conversation, session_id) is None:
            session.add(Conversation(id=session_id, user_id="guest", status="进行中"))
        session.add_all(
            [
                Message(conversation_id=session_id, role=role, content=content)
                for role, content in messages
            ]
        )
        session.commit()
