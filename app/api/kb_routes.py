from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from langchain_core.embeddings import Embeddings
from starlette.concurrency import run_in_threadpool

from ..db.database import Database
from ..knowledge.errors import KnowledgeUnavailable
from ..knowledge.materials import (
    MAX_MATERIAL_BYTES,
    MaterialError,
    MaterialIndexError,
    MaterialNotFound,
    MaterialSaveResult,
    MaterialStore,
)
from ..knowledge.retrieval import KnowledgeBase
from ..knowledge.vector_store import VectorStore
from ..knowledge.vectorization import VectorizationBusy, VectorizationTasks
from ..repositories import knowledge as repo
from .deps import (
    get_database_dep,
    get_embeddings_dep,
    get_knowledge_dep,
    get_material_store_dep,
    get_vector_store_dep,
    get_vector_tasks_dep,
)
from .kb_schemas import KnowledgeSearchRequest, ManualMaterialRequest


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/kb", tags=["knowledge"])


def _material_stats(database: Database, materials: list[dict[str, object]]) -> dict:
    counts = repo.status_counts(database)
    return {
        **counts,
        "materials": len(materials),
        "errors": sum(item["state"] == "error" for item in materials),
    }


def _raise_material_error(exc: Exception) -> None:
    if isinstance(exc, MaterialNotFound):
        raise HTTPException(status_code=404, detail="材料文件不存在") from None
    if isinstance(exc, MaterialError):
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if isinstance(exc, MaterialIndexError):
        raise HTTPException(
            status_code=500,
            detail=f"材料 {exc.name} 已保存，但知识块入库失败；请在清单中重试入库",
        ) from None
    raise exc


def _busy() -> HTTPException:
    return HTTPException(
        status_code=409,
        detail="已有向量化任务正在运行，完成后再保存或重试材料",
    )


def _summary(store: MaterialStore, name: str) -> dict[str, object]:
    detail = store.material_detail(name)
    detail.pop("raw", None)
    detail.pop("chunks", None)
    return detail


def _save_upload_locked(
    store: MaterialStore,
    tasks: VectorizationTasks,
    filename: str,
    data: bytes,
) -> MaterialSaveResult:
    """在工作线程里同时持锁和保存，避免在线程锁上跨 await。"""

    with tasks.material_write():
        return store.save_upload(filename, data)


@router.get("/materials")
def list_materials(
    database: Database = Depends(get_database_dep),
    store: MaterialStore = Depends(get_material_store_dep),
) -> dict[str, object]:
    materials = store.list_materials()
    return {"materials": materials, "stats": _material_stats(database, materials)}


@router.get("/materials/{name}")
def material_detail(
    name: str, store: MaterialStore = Depends(get_material_store_dep)
) -> dict[str, object]:
    try:
        return store.material_detail(name)
    except Exception as exc:
        _raise_material_error(exc)
        raise AssertionError("unreachable")


@router.post("/materials/preview")
def preview_manual(
    body: ManualMaterialRequest,
    store: MaterialStore = Depends(get_material_store_dep),
) -> dict[str, object]:
    try:
        return store.preview_manual(body.title, body.content_type, body.content)
    except Exception as exc:
        _raise_material_error(exc)
        raise AssertionError("unreachable")


@router.post("/materials/preview/upload")
async def preview_upload(
    file: UploadFile = File(...),
    store: MaterialStore = Depends(get_material_store_dep),
) -> dict[str, object]:
    data = await file.read(MAX_MATERIAL_BYTES + 1)
    try:
        return await run_in_threadpool(
            store.preview_upload, file.filename or "", data
        )
    except Exception as exc:
        _raise_material_error(exc)
        raise AssertionError("unreachable")


@router.post("/materials/manual")
def save_manual(
    body: ManualMaterialRequest,
    store: MaterialStore = Depends(get_material_store_dep),
    tasks: VectorizationTasks = Depends(get_vector_tasks_dep),
) -> dict[str, object]:
    try:
        with tasks.material_write():
            result = store.save_manual(body.title, body.content_type, body.content)
        return {
            **result.__dict__,
            "material": _summary(store, result.name),
        }
    except VectorizationBusy:
        raise _busy() from None
    except Exception as exc:
        _raise_material_error(exc)
        raise AssertionError("unreachable")


@router.post("/materials/upload")
async def save_upload(
    file: UploadFile = File(...),
    store: MaterialStore = Depends(get_material_store_dep),
    tasks: VectorizationTasks = Depends(get_vector_tasks_dep),
) -> dict[str, object]:
    data = await file.read(MAX_MATERIAL_BYTES + 1)
    try:
        result = await run_in_threadpool(
            _save_upload_locked, store, tasks, file.filename or "", data
        )
        summary = await run_in_threadpool(_summary, store, result.name)
        return {**result.__dict__, "material": summary}
    except VectorizationBusy:
        raise _busy() from None
    except Exception as exc:
        _raise_material_error(exc)
        raise AssertionError("unreachable")


@router.post("/materials/{name}/retry")
def retry_material(
    name: str,
    store: MaterialStore = Depends(get_material_store_dep),
    tasks: VectorizationTasks = Depends(get_vector_tasks_dep),
) -> dict[str, object]:
    try:
        with tasks.material_write():
            result = store.retry_index(name)
        return {**result.__dict__, "material": _summary(store, result.name)}
    except VectorizationBusy:
        raise _busy() from None
    except Exception as exc:
        _raise_material_error(exc)
        raise AssertionError("unreachable")


@router.get("/status")
def status(
    database: Database = Depends(get_database_dep),
    knowledge: KnowledgeBase = Depends(get_knowledge_dep),
    tasks: VectorizationTasks = Depends(get_vector_tasks_dep),
) -> dict[str, object]:
    return {
        "chunks": repo.status_counts(database),
        "vectorization": tasks.snapshot(),
        "search": _search_metadata(knowledge),
    }


@router.get("/vectorize")
def vectorize_status(
    database: Database = Depends(get_database_dep),
    tasks: VectorizationTasks = Depends(get_vector_tasks_dep),
) -> dict[str, object]:
    return {**tasks.snapshot(), "pending_now": repo.count_pending(database)}


@router.post("/vectorize", status_code=202)
def start_vectorize(
    database: Database = Depends(get_database_dep),
    store: VectorStore = Depends(get_vector_store_dep),
    embeddings: Embeddings = Depends(get_embeddings_dep),
    tasks: VectorizationTasks = Depends(get_vector_tasks_dep),
) -> dict[str, object]:
    return tasks.start(database, store, embeddings)


@router.post("/search")
def search(
    body: KnowledgeSearchRequest,
    knowledge: KnowledgeBase = Depends(get_knowledge_dep),
) -> dict[str, object]:
    try:
        report = knowledge.search_with_diagnostics(body.query, category=body.category)
    except KnowledgeUnavailable:
        raise HTTPException(
            status_code=503, detail="嵌入服务或向量库暂时不可用，请稍后重试"
        ) from None
    return {
        "query": body.query,
        **_search_metadata(knowledge),
        **report,
    }


def _search_metadata(knowledge):
    result = {"top_k": knowledge.top_k, "min_score": knowledge.min_score}
    if getattr(knowledge, "strategy", "dense") != "dense":
        result.update(strategy=knowledge.strategy, score_type=knowledge.score_type)
    return result
