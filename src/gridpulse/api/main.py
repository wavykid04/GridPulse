"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import gridpulse
from gridpulse.api.routes import api, ops
from gridpulse.config import Settings, get_settings
from gridpulse.logging import configure_logging
from gridpulse.storage.db import get_database

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        get_database(settings.database_url).create_all()
        if not settings.api_keys:
            logger.warning("GRIDPULSE_API_KEYS is empty: API authentication is DISABLED")
        yield

    app = FastAPI(title="GridPulse", version=gridpulse.__version__, lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["X-API-Key", "Content-Type"],
    )
    app.include_router(ops)
    app.include_router(api)
    if settings.dashboard_dir is not None and settings.dashboard_dir.is_dir():
        app.mount(
            "/dashboard", StaticFiles(directory=settings.dashboard_dir, html=True), name="dashboard"
        )
    return app
