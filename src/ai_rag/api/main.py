from fastapi import FastAPI

from .config import ApiSettings, get_settings
from .dependencies import build_service_modules
from .conversations import router as conversations_router
from .documents import router as documents_router
from .errors import install_error_handlers
from .health import router as health_router


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    selected_settings = settings or get_settings()
    app = FastAPI(
        title="StudentStudyBuddy API",
        version="0.1.0",
        debug=False,
    )
    app.state.settings = selected_settings
    app.state.service_modules = build_service_modules()
    app.include_router(health_router, prefix=selected_settings.api_prefix)
    app.include_router(documents_router, prefix=selected_settings.api_prefix)
    app.include_router(conversations_router, prefix=selected_settings.api_prefix)
    install_error_handlers(app)
    return app


app = create_app()
