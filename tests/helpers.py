import json

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import Conversation, Faq, Message, Ticket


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


def faq_rows(app) -> list[Faq]:
    with app.state.database.session() as session:
        rows = session.scalars(select(Faq).order_by(Faq.id)).all()
        session.expunge_all()
        return list(rows)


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
