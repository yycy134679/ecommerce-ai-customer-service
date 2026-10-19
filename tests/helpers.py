import json

from fastapi.testclient import TestClient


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
