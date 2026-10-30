"""飞轮审核、满意度反馈与观测报表。"""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ..db.models import EvalRun, ReviewQueue, TurnEvidence
from ..flywheel import service
from ..flywheel.confidence import VERSION as CONFIDENCE_VERSION

router = APIRouter(prefix="/api", tags=["flywheel"])


class Feedback(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    turn_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]


class Approval(BaseModel):
    approved_answer: str = Field(min_length=1, max_length=20000)


class JobRequest(BaseModel):
    confirmed: bool = False


def call(action):
    try:
        return action()
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@router.post("/feedback")
def feedback(body: Feedback, request: Request):
    call(
        lambda: service.feedback(
            request.app.state.database, body.conversation_id, body.turn_id, body.rating
        )
    )
    return {"ok": True}


@router.get("/feedback/turns/{conversation_id}")
def turns(conversation_id: str, request: Request):
    with request.app.state.database.session() as db:
        return [
            {"turn_id": row.id, "message_id": row.assistant_message_id}
            for row in db.scalars(
                select(TurnEvidence)
                .where(TurnEvidence.conversation_id == conversation_id)
                .order_by(TurnEvidence.created_at, TurnEvidence.id)
            )
        ]


@router.get("/review/queue")
def queue(
    request: Request,
    status: Literal["待审", "通过", "驳回", "全部"] = "待审",
    page: int = Query(1, ge=1),
):
    return {"items": service.review_list(request.app.state.database, status, page)}


@router.get("/review/{item_id}")
def detail(item_id: int, request: Request, page: int = Query(1, ge=1)):
    return call(
        lambda: service.review_detail(request.app.state.database, item_id, page)
    )


@router.post("/review/{item_id}/approve")
def approve(item_id: int, body: Approval, request: Request):
    if not body.approved_answer.strip():
        raise HTTPException(422, "核准答案不能为空")
    try:
        return call(
            lambda: service.review_decide(
                request.app, item_id, body.approved_answer.strip()
            )
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            502, "知识发布失败，待审状态保留，请检查嵌入服务及向量库后重试"
        ) from None


@router.post("/review/{item_id}/reject")
def reject(item_id: int, request: Request):
    return call(lambda: service.review_decide(request.app, item_id))


@router.get("/observability/overview")
def overview(request: Request):
    root = request.app.state.settings.flywheel_dir / "reports"
    result = {}
    for key, filename in (
        ("cost", "cost_by_intent"),
        ("confidence", "confidence_calibration"),
    ):
        try:
            path = root / f"{filename}.json"
            result[key] = {
                "present": path.exists(),
                "data": json.loads(path.read_text()) if path.exists() else None,
            }
        except Exception:
            result[key] = {"present": False, "error": "报告读取失败"}
    result["confidence"]["active_threshold"] = (
        request.app.state.settings.evidence_confidence_threshold
    )
    result["confidence"]["engine_version"] = CONFIDENCE_VERSION
    from ..rag_eval.data import load_dataset
    try:
        cases = load_dataset()
        result["confidence"]["dataset_version"] = cases[0].get("dataset_version") if cases else None
    except (OSError, ValueError, KeyError):
        result["confidence"]["dataset_version"] = None
        result["confidence"]["dataset_error"] = "当前题集读取失败"
    result["confidence"]["collection"] = request.app.state.settings.milvus_collection
    try:
        with request.app.state.database.session() as db:
            result["evaluation"] = {
                "present": True,
                "dataset_version": result["confidence"]["dataset_version"],
                "runs": [
                    service.as_dict(row)
                    for row in db.scalars(
                        select(EvalRun)
                        .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
                        .limit(10)
                    )
                ],
            }
            result["review_counts"] = dict(
                db.execute(
                    select(ReviewQueue.review_status, func.count()).group_by(
                        ReviewQueue.review_status
                    )
                ).all()
            )
    except Exception:
        result["evaluation"] = {"present": False, "error": "评估记录读取失败"}
    result["jobs"] = request.app.state.flywheel_jobs.snapshot()
    return result


@router.post("/observability/jobs/{name}", status_code=202)
def job(name: str, body: JobRequest, request: Request):
    return call(lambda: request.app.state.flywheel_jobs.start(name, body.confirmed))
