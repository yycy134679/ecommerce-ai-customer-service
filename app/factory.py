import logging
from pathlib import Path

from fastapi import FastAPI

from .config import Settings, load_settings
from .db.database import Database
from .model import build_chat_model
from .routes import router
from .tools.registry import build_registry


WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        app_logger.addHandler(handler)
    app_logger.propagate = False
    app = FastAPI(title="MewHelp 售后客服")
    app.state.settings = settings
    app.state.chat_model = build_chat_model(settings)
    app.state.database = Database(settings.database_url)
    app.state.tool_registry = build_registry(app.state.database)
    app.include_router(router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.frontend("/", directory=WEB_DIR)

    return app
