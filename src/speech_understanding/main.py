"""Uvicorn entrypoint: ``uvicorn speech_understanding.main:app``."""

from __future__ import annotations

from .api import create_app

app = create_app()
