import logging
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langchain_core.language_models import BaseChatModel

from .agent.intent import IntentClassifier
from .agent.runtime import AgentRuntime
from .api.kb_routes import router as kb_router
from .api.rag_eval_routes import router as rag_eval_router
from .config import Settings, load_settings
from .db.database import Database
from .knowledge.materials import MaterialStore
from .knowledge.understanding import QueryUnderstanding
from .knowledge.answering import EvidenceGuard
from .knowledge.retrieval import KnowledgeBase
from .knowledge.vectorization import VectorizationTasks
from .knowledge.vector_store import MilvusVectorStore
from .model import (
    build_chat_model,
    build_coreference_model,
    build_embedding_model,
    build_intent_model,
    build_reranker_model,
    build_summary_model,
)
from .routes import router
from .tools.registry import build_registry


WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(
    settings: Settings | None = None,
    *,
    chat_model: BaseChatModel | None = None,
    coreference_model: BaseChatModel | None = None,
    intent_model: BaseChatModel | IntentClassifier | None = None,
    summary_model: BaseChatModel | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    if not any(type(handler) is logging.StreamHandler for handler in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        app_logger.addHandler(handler)
    log_path = Path("log/app.log").resolve()
    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in app_logger.handlers
    ):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
        )
        app_logger.addHandler(file_handler)
    app_logger.propagate = False

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        await application.state.agent_runtime.start(
            model=application.state.chat_model,
            coreference_model=application.state.coreference_model,
            intent_model=application.state.intent_model,
            summary_model=application.state.summary_model,
            registry=application.state.tool_registry,
            knowledge=application.state.knowledge,
        )
        try:
            yield
        finally:
            await application.state.agent_runtime.close()

    app = FastAPI(title="MewHelp 售后客服", lifespan=lifespan)
    app.state.settings = settings
    app.state.chat_model = chat_model or build_chat_model(settings)
    app.state.coreference_model = (
        coreference_model if coreference_model is not None
        else chat_model if chat_model is not None
        else build_coreference_model(settings)
    )
    app.state.intent_model = intent_model or build_intent_model(settings, app.state.chat_model)
    app.state.summary_model = summary_model or build_summary_model(settings)
    app.state.database = Database(settings.database_url)
    app.state.material_store = MaterialStore(settings.knowledge_dir, app.state.database)
    app.state.vector_tasks = VectorizationTasks(batch_size=32)
    app.state.embeddings = build_embedding_model(settings)
    app.state.vector_store = MilvusVectorStore(
        settings.milvus_uri, settings.milvus_collection, hybrid=True,
        embedding_text_format=settings.embedding_text_format,
    )
    app.state.knowledge = KnowledgeBase(
        database=app.state.database,
        store=app.state.vector_store,
        embeddings=app.state.embeddings,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
        strategy=settings.retrieval_strategy,
        reranker=build_reranker_model(settings),
        understanding=QueryUnderstanding(app.state.chat_model, settings.structured_output_method),
        guard=EvidenceGuard(app.state.chat_model, settings.structured_output_method),
        rerank_min_score=settings.rerank_min_score,
        rerank_top_k=settings.rerank_top_k,
    )
    app.state.tool_registry = build_registry(app.state.database, settings)
    app.state.agent_runtime = AgentRuntime(settings, app.state.database)
    app.include_router(router)
    app.include_router(kb_router)
    app.include_router(rag_eval_router)
    from .api.flywheel_routes import router as flywheel_router
    from .flywheel.jobs import Jobs
    app.state.flywheel_jobs = Jobs()
    app.include_router(flywheel_router)

    @app.get("/review", include_in_schema=False)
    def review_page():
        return FileResponse(WEB_DIR / "review.html", media_type="text/html")

    @app.get("/observability", include_in_schema=False)
    def observability_page():
        return FileResponse(WEB_DIR / "observability.html", media_type="text/html")

    @app.get("/admin", include_in_schema=False)
    def admin_page():
        return FileResponse(WEB_DIR / "admin.html", media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/kb", include_in_schema=False)
    def knowledge_page() -> FileResponse:
        return FileResponse(WEB_DIR / "kb.html", media_type="text/html")

    @app.get("/rag-eval", include_in_schema=False)
    def evaluation_page() -> FileResponse:
        return FileResponse(WEB_DIR / "rag-eval.html", media_type="text/html")

    app.frontend("/", directory=WEB_DIR)

    return app
