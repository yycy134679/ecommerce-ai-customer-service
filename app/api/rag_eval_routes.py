from __future__ import annotations

import threading
from typing import Literal
from fastapi import APIRouter, HTTPException, Request, Query, Path as PathParam
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..rag_eval import report as report_builder
from ..rag_eval.data import load_dataset
from ..rag_eval.manager import EvaluationManager, EvaluationBusy
from ..rag_eval.ledger import ClaimLedger, ReviewStatus, LEDGER_STRATEGY, markdown as ledger_markdown

router = APIRouter(prefix="/api/rag-eval")
_manager_lock = threading.Lock()


def manager(request: Request):
    with _manager_lock:
        if not hasattr(request.app.state, "rag_eval"):
            request.app.state.rag_eval = EvaluationManager(request.app.state.settings, request.app.state.database)
        return request.app.state.rag_eval


class RunRequest(BaseModel):
    mode: Literal["retrieval", "end_to_end"] = "retrieval"
    ids: list[str] | None = Field(default=None, min_length=1, max_length=300)
    buckets: list[str] | None = Field(default=None, min_length=1, max_length=5)


def call(action):
    try:
        return action()
    except EvaluationBusy as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0])) from None


@router.get("/dataset")
def dataset(request: Request):
    cases = load_dataset()
    return {"version": cases[0]["dataset_version"], "total": len(cases), "cases": cases,
            "config": {"llm_model": request.app.state.settings.llm_model,
                       "rag_eval_concurrency": request.app.state.settings.rag_eval_concurrency},
            "resolved_count": sum(bool(c.get("resolution")) for c in cases),
            "issue_count": sum(bool(c["issues"]) for c in cases)}


class ClaimReviewRequest(BaseModel):
    status: ReviewStatus
    note: str = Field(default="", max_length=4000)


@router.get("/ledger")
def ledger_list(request: Request, run_id: str | None = None,
                status: Literal["all", "pending", "confirmed", "false_positive", "uncertain"] = "pending",
                page: int = Query(default=1, ge=1)):
    return call(lambda: ClaimLedger(manager(request).storage).listing(run_id, status, page))


@router.get("/runs/{run_id}/ledger/{case_id}/{strategy}")
def ledger_detail(run_id: str, case_id: str, strategy: str, request: Request):
    return call(lambda: ClaimLedger(manager(request).storage).detail(run_id, case_id, strategy))


@router.put("/runs/{run_id}/ledger/{case_id}/{strategy}/claims/{claim_index}")
def ledger_save(run_id: str, case_id: str, strategy: str, body: ClaimReviewRequest, request: Request,
                claim_index: int = PathParam(ge=0)):
    return call(lambda: ClaimLedger(manager(request).storage).save(
        run_id, case_id, strategy, claim_index, body.status, body.note))


@router.get("/runs")
def runs(request: Request):
    return {"runs": manager(request).list_runs()}


@router.post("/runs", status_code=202)
def create(body: RunRequest, request: Request):
    return call(lambda: manager(request).create(ids=body.ids, buckets=body.buckets, mode=body.mode))


@router.get("/runs/{run_id}")
def detail(run_id: str, request: Request):
    return call(lambda: manager(request).detail(run_id))


@router.post("/runs/{run_id}/stop")
def stop(run_id: str, request: Request):
    return call(lambda: manager(request).stop(run_id))


@router.post("/runs/{run_id}/resume", status_code=202)
def resume(run_id: str, request: Request):
    return call(lambda: manager(request).resume(run_id))


@router.get("/runs/{run_id}/export")
def export(run_id: str, request: Request, format: str = "json"):
    import json
    store = manager(request).storage
    run = call(lambda: store.get_run(run_id))
    results = store.results(run_id)
    if format == "markdown":
        content = report_builder.markdown(
            report_builder.build(run, results, store.ledger_state(run_id), store.retrievals(run_id)))
        content += ledger_markdown(ClaimLedger(store).cases(run_id))
        return Response(content, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'})
    if format != "json":
        raise HTTPException(422, "仅支持 json 或 markdown")
    public = manager(request).public(run)
    return Response(json.dumps({"run": public, "cases": run["snapshot"]["cases"], "results": results, "retrievals": store.retrievals(run_id), "claim_reviews": [r for r in store.claim_reviews(run_id) if r["strategy"] == LEDGER_STRATEGY]}, ensure_ascii=False, indent=2),
                    media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'})


@router.get("/runs/{run_id}/progress")
def progress(run_id: str, request: Request):
    detail = call(lambda: manager(request).detail(run_id))
    detail["results"] = [{k: r[k] for k in ("id", "bucket", "strategy", "status", "metrics", "error") if k in r}
                         for r in detail["results"]]
    detail.pop("cases")
    return detail


@router.get("/runs/{run_id}/report")
def run_report(run_id: str, request: Request):
    store = manager(request).storage
    run = call(lambda: store.get_run(run_id))
    results = store.results(run_id)
    return report_builder.build(run, results, store.ledger_state(run_id), store.retrievals(run_id))


@router.get("/runs/{run_id}/cases/{case_id}")
def case_detail(run_id: str, case_id: str, request: Request):
    detail = call(lambda: manager(request).detail(run_id))
    cases = [c for c in detail["cases"] if c["id"] == case_id]
    if not cases:
        raise HTTPException(404, "本次运行不包含该题")
    results = []
    for result in (r for r in detail["results"] if r["id"] == case_id):
        if result.get("status") == "completed":
            result = {**result, "retrieval": report_builder.case_retrieval(cases[0], result.get("hits") or [])}
        results.append(result)
    return {"case": cases[0], "results": results}
