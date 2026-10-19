from pathlib import Path

from fastapi import FastAPI

from .config import Settings, load_settings
from .model import build_chat_model
from .routes import router
from .sessions import SessionStore


WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(title="MewHelp 售后客服")
    app.state.settings = settings
    app.state.chat_model = build_chat_model(settings)
    app.state.sessions = SessionStore()
    app.include_router(router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.frontend("/", directory=WEB_DIR)

    return app
