import sqlite3
from urllib.parse import quote

from fastapi import APIRouter, Depends

from .config import ApiSettings
from .dependencies import get_api_settings
from .errors import ApiError

router = APIRouter()


def _ensure_local_workspace(settings: ApiSettings) -> None:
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
            workspace = connection.execute(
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

    if workspace is None:
        raise ApiError(
            503,
            "workspace_unavailable",
            "The local personal workspace has not been initialized.",
        )


@router.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "live"}


@router.get("/health/ready")
def ready(
    settings: ApiSettings = Depends(get_api_settings),
) -> dict[str, str]:
    _ensure_local_workspace(settings)
    return {"status": "ready"}
