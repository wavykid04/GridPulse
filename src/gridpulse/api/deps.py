"""FastAPI dependencies: settings, database, queue, blob store, API-key auth."""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader
from redis import Redis
from sqlalchemy.orm import Session

from gridpulse.config import Settings
from gridpulse.storage.blob import BlobStore, get_blob_store
from gridpulse.storage.db import Database, get_database
from gridpulse.worker.tasks import get_redis

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_db(settings: SettingsDep) -> Database:
    return get_database(settings.database_url)


def get_session(db: Annotated[Database, Depends(get_db)]) -> Iterator[Session]:
    with db.session() as s:
        yield s


def get_redis_conn(settings: SettingsDep) -> Redis:
    return get_redis(settings)


def get_blob(settings: SettingsDep) -> BlobStore:
    return get_blob_store(settings)


def require_api_key(
    settings: SettingsDep, key: Annotated[str | None, Depends(api_key_header)]
) -> None:
    if not settings.api_keys:
        return  # auth disabled (local development); a warning is logged at startup
    if key is None or not any(secrets.compare_digest(key, k) for k in settings.api_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "APIKey"},
        )


DbDep = Annotated[Database, Depends(get_db)]
SessionDep = Annotated[Session, Depends(get_session)]
RedisDep = Annotated[Redis, Depends(get_redis_conn)]
BlobDep = Annotated[BlobStore, Depends(get_blob)]
