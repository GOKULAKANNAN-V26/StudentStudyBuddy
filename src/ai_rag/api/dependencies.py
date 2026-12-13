import sqlite3
from dataclasses import dataclass
from types import ModuleType
from urllib.parse import quote

from fastapi import Request

from ai_rag import (
    collection_service,
    conversation_service,
    document_registry,
    knowledge_service,
    memory_service,
    workspace_service,
)

from .config import ApiSettings
from .errors import ApiError


@dataclass(frozen=True)
class ServiceModules:
    knowledge: ModuleType
    workspace: ModuleType
    documents: ModuleType
    conversations: ModuleType
    collections: ModuleType
    memories: ModuleType


def build_service_modules() -> ServiceModules:
    return ServiceModules(
        knowledge=knowledge_service,
        workspace=workspace_service,
        documents=document_registry,
        conversations=conversation_service,
        collections=collection_service,
        memories=memory_service,
    )


def get_api_settings(request: Request) -> ApiSettings:
    return request.app.state.settings


def get_service_modules(request: Request) -> ServiceModules:
    return request.app.state.service_modules


def get_local_workspace_id(settings: ApiSettings) -> str:
    database_path = settings.database_path
    if not database_path.is_file():
        raise ApiError(
            503,
            "workspace_unavailable",
            "The local workspace database is not available.",
        )

    database_uri = (
        f"file:{quote(str(database_path.resolve()), safe='/:')}?mode=ro"
    )
    try:
        connection = sqlite3.connect(database_uri, uri=True, timeout=1)
        try:
            row = connection.execute(
                """
                SELECT id FROM workspaces
                WHERE owner_id = ? AND kind = 'personal'
                LIMIT 1
                """,
                (settings.owner_id,),
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise ApiError(
            503,
            "workspace_unavailable",
            "The local workspace database is unavailable or invalid.",
        ) from error

    if row is None:
        raise ApiError(
            503,
            "workspace_unavailable",
            "The local personal workspace has not been initialized.",
        )
    return str(row[0])
