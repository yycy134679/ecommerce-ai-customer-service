"""真实模型飞轮闭环；使用独立业务库、Milvus集合与独立知识目录。"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import load_settings
from app.db.base import Base
from app.db.models import LowConfidenceQuestion
from app.factory import create_app
from app.flywheel.service import process_pending
from app.knowledge.vector_store import MilvusVectorStore
from scripts.acceptance_ch08 import parse_sse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not args.live:
        parser.error("请明确传入 --live")
    root = Path("data/ch09/acceptance") / (
        datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid4().hex[:6]
    )
    root.mkdir(parents=True)
    settings = load_settings().model_copy(
        update={
            "database_url": f"sqlite:///{root.resolve()}/business.sqlite",
            "checkpoint_path": root / "checkpoints.sqlite",
            "knowledge_dir": root / "knowledge",
            "flywheel_dir": root,
            "evidence_selfcheck": True,
            "milvus_collection": "ch09_acceptance_" + uuid4().hex,
        }
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.database.engine)
    store = MilvusVectorStore(
        settings.milvus_uri, settings.milvus_collection, hybrid=True
    )
    store.ensure_collection()
    app.state.vector_store = store
    app.state.knowledge._store = store

    async def discover():
        return []

    app.state.tool_registry.discover = discover
    question = "宠物饮水机的滤芯应该多久更换一次？"
    report = {
        "question": question,
        "isolation": "独立SQLite、知识材料目录和Milvus集合；模型与嵌入为真实服务",
        "steps": [],
    }

    def save():
        (root / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )

    with TestClient(app) as client:

        def chat():
            response = client.post(
                "/chat/stream",
                json={"session_id": "ch09-isolated-" + root.name, "message": question},
            )
            events = parse_sse(response.text)
            step = {
                "events": events,
                "answer": "".join(
                    x["data"].get("content", "")
                    for x in events
                    if x["event"] == "token"
                ),
            }
            report["steps"].append(step)
            save()
            return events

        first = chat()
        assert any(x["event"] == "done" for x in first), "首次聊天未完成"
        with app.state.database.session() as db:
            pool = list(db.scalars(select(LowConfidenceQuestion)))
            assert pool, "未知知识未落池"
            report["first_pool"] = [
                {
                    "question": x.question,
                    "entry_point": x.entry_point,
                    "retrieved_chunks": x.retrieved_chunks,
                }
                for x in pool
            ]
        stats = client.portal.call(
            process_pending, app.state.database, app.state.chat_model, settings
        )
        report["pipeline"] = stats
        save()
        queue = client.get("/api/review/queue").json()["items"]
        assert len(queue) == 1, "未生成待审缺口"
        rid = queue[0]["id"]
        report["detail"] = client.get(f"/api/review/{rid}").json()
        published = client.post(
            f"/api/review/{rid}/approve",
            json={"approved_answer": "宠物饮水机的滤芯建议每 30 天更换一次。"},
        )
        report["publish_status"] = published.status_code
        save()
        assert published.status_code == 200, published.text
        second = chat()
        assert "30" in report["steps"][-1]["answer"], "发布后未答出核准答案"
        turn = next(x["data"]["turn_id"] for x in second if x["event"] == "done")
        feedback = client.post(
            "/api/feedback",
            json={
                "conversation_id": "ch09-isolated-" + root.name,
                "turn_id": turn,
                "rating": "down",
            },
        )
        assert feedback.status_code == 200
        client.portal.call(
            process_pending, app.state.database, app.state.chat_model, settings
        )
        detail = client.get(f"/api/review/{rid}").json()
        assert detail["item"]["occurrence_count"] == 2
        raw = next(
            x for x in detail["questions"] if x["entry_point"] == "user_feedback"
        )
        assert raw["retrieved_chunks"], "正常回答后反馈未回捞证据"
        report["feedback_detail"] = detail
        report["passed"] = True
        save()
    print(str(root / "report.json"))


if __name__ == "__main__":
    main()
