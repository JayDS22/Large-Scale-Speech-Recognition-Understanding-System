"""FastAPI application factory."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import get_settings
from .routes import router
from .websocket import register_websocket

log = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Speech Understanding API",
        version=__version__,
        description="REST + WebSocket interface for ASR + NLU over People's Speech.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="/api")
    register_websocket(app)

    web_dir = Path(settings.web_dir)
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=web_dir, html=False), name="static")

        @app.get("/", include_in_schema=False, response_model=None)
        def root():
            index = web_dir / "index.html"
            if index.exists():
                return FileResponse(index)
            return JSONResponse({"status": "ok", "ui": "missing"})

    return app
