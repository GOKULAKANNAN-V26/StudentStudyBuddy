import hashlib
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from ai_rag.upload_validation import (
    UploadLimits,
    get_upload_limits,
    validate_file_content,
    validate_upload_batch,
)

from .config import ApiSettings
from .dependencies import (
    ServiceModules,
    get_api_settings,
    get_local_workspace_id,
    get_service_modules,
)
from .errors import ApiError

logger = logging.getLogger(__name__)
router = APIRouter()

DocumentStatus = Literal["processing", "ready", "failed", "deleting"]


def _safe_filename(filename: str) -> str:
    return Path(filename.replace("\\", "/")).name


def _upload_validation_error(
    files: list[UploadFile],
    error: ValueError,
    limits: UploadLimits,
) -> ApiError:
    sizes = [file.size for file in files]
    over_limit = (
        len(files) > limits.max_files_per_batch
        or any(size is not None and size > limits.max_file_bytes for size in sizes)
        or (
            all(size is not None for size in sizes)
            and sum(int(size) for size in sizes) > limits.max_batch_bytes
        )
    )
    return ApiError(
        413 if over_limit else 400,
        "upload_too_large" if over_limit else "invalid_upload",
        str(error),
    )


def _validate_upload_metadata(
    files: list[UploadFile],
    limits: UploadLimits,
) -> None:
    if not files:
        raise ApiError(400, "invalid_upload", "Select at least one document.")

    # UploadFile.size may be unknown for non-standard ASGI upload implementations.
    metadata = [
        SimpleNamespace(
            name=file.filename or "",
            size=file.size if file.size is not None else 1,
        )
        for file in files
    ]
    try:
        validate_upload_batch(metadata, limits=limits)
    except ValueError as error:
        raise _upload_validation_error(files, error, limits) from error


def _document_view(
    record: dict[str, Any],
    *,
    duplicate: bool | None = None,
) -> dict[str, Any]:
    status: DocumentStatus = (
        "deleting"
        if record.get("deletion_state") is not None
        else record["status"]
    )
    result: dict[str, Any] = {
        "id": record["id"],
        "filename": _safe_filename(str(record["filename"])),
        "file_type": record["file_type"],
        "file_size": record["file_size"],
        "status": status,
        "chunk_count": record["chunk_count"],
        "created_at": record["created_at"],
        "indexed_at": record["indexed_at"],
        "error": (
            "Document processing failed. Retry the upload."
            if status == "failed"
            else None
        ),
    }
    if duplicate is not None:
        result["duplicate"] = duplicate
    return result


def _failed_upload_view(
    filename: str,
    content: bytes,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if record is not None:
        return _document_view(record, duplicate=False)

    safe_filename = _safe_filename(filename)
    suffix = Path(safe_filename).suffix.lstrip(".").upper()
    return {
        "id": None,
        "filename": safe_filename,
        "file_type": suffix,
        "file_size": len(content),
        "status": "failed",
        "chunk_count": 0,
        "created_at": None,
        "indexed_at": None,
        "error": (
            "Document processing failed. Check that it contains readable text "
            "and retry the upload."
        ),
        "duplicate": False,
    }


def _find_record_by_content(
    services: ServiceModules,
    workspace_id: str,
    owner_id: str,
    content: bytes,
    settings: ApiSettings,
) -> dict[str, Any] | None:
    content_hash = hashlib.sha256(content).hexdigest()
    try:
        records = services.documents.list_documents(
            workspace_id,
            owner_id,
            database_path=settings.database_path,
        )
    except (sqlite3.Error, RuntimeError):
        logger.exception("Could not retrieve the failed document record.")
        return None
    return next(
        (record for record in records if record["content_hash"] == content_hash),
        None,
    )


@router.get("/documents")
def list_workspace_documents(
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, list[dict[str, Any]]]:
    workspace_id = get_local_workspace_id(settings)
    try:
        records = services.documents.list_documents(
            workspace_id,
            settings.owner_id,
            database_path=settings.database_path,
        )
    except (sqlite3.Error, RuntimeError) as error:
        raise ApiError(
            503,
            "document_library_unavailable",
            "The document library is currently unavailable.",
        ) from error
    return {"documents": [_document_view(record) for record in records]}


@router.post("/documents")
async def upload_workspace_documents(
    response: Response,
    files: list[UploadFile] = File(...),
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, list[dict[str, Any]]]:
    workspace_id = get_local_workspace_id(settings)
    limits = get_upload_limits()
    _validate_upload_metadata(files, limits)

    contents: list[tuple[str, bytes]] = []
    total_bytes = 0
    for uploaded_file in files:
        filename = _safe_filename(uploaded_file.filename or "")
        try:
            content = await uploaded_file.read(limits.max_file_bytes + 1)
        except OSError as error:
            raise ApiError(
                400,
                "upload_read_failed",
                "An uploaded document could not be read.",
            ) from error
        if len(content) > limits.max_file_bytes:
            raise ApiError(
                413,
                "upload_too_large",
                "An uploaded document exceeds the per-file size limit.",
            )
        total_bytes += len(content)
        if total_bytes > limits.max_batch_bytes:
            raise ApiError(
                413,
                "upload_too_large",
                "The combined upload exceeds the batch size limit.",
            )
        contents.append((filename, content))

    actual_metadata = [
        SimpleNamespace(name=filename, size=len(content))
        for filename, content in contents
    ]
    try:
        validate_upload_batch(actual_metadata, limits=limits)
        for filename, content in contents:
            validate_file_content(filename, content, limits=limits)
    except ValueError as error:
        safe_message = str(error)
        raise ApiError(400, "invalid_upload", safe_message) from error

    results: list[dict[str, Any]] = []
    processed_any = False
    failed_any = False
    for filename, content in contents:
        try:
            record, processed = await run_in_threadpool(
                services.knowledge.ingest_document,
                workspace_id,
                settings.owner_id,
                filename,
                content,
                database_path=settings.database_path,
                storage_root=settings.storage_root,
            )
            processed_any = processed_any or processed
            results.append(_document_view(record, duplicate=not processed))
        except Exception:
            logger.exception("Document ingestion failed for %s.", filename)
            record = _find_record_by_content(
                services,
                workspace_id,
                settings.owner_id,
                content,
                settings,
            )
            results.append(_failed_upload_view(filename, content, record))
            failed_any = True

    response.status_code = 207 if failed_any else 201 if processed_any else 200
    return {"documents": results}


@router.get("/documents/{document_id}")
def get_workspace_document(
    document_id: str,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, Any]:
    workspace_id = get_local_workspace_id(settings)
    try:
        record = services.documents.get_document(
            workspace_id,
            settings.owner_id,
            document_id,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise ApiError(404, "document_not_found", "Document was not found.") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise ApiError(
            503,
            "document_library_unavailable",
            "The document library is currently unavailable.",
        ) from error
    return _document_view(record)


@router.delete("/documents/{document_id}")
def delete_workspace_document(
    document_id: str,
    settings: ApiSettings = Depends(get_api_settings),
    services: ServiceModules = Depends(get_service_modules),
) -> dict[str, Any]:
    workspace_id = get_local_workspace_id(settings)
    try:
        services.documents.get_document(
            workspace_id,
            settings.owner_id,
            document_id,
            database_path=settings.database_path,
        )
    except LookupError as error:
        raise ApiError(404, "document_not_found", "Document was not found.") from error
    except (sqlite3.Error, RuntimeError) as error:
        raise ApiError(
            503,
            "document_library_unavailable",
            "The document library is currently unavailable.",
        ) from error

    try:
        result = services.knowledge.delete_workspace_document(
            workspace_id,
            settings.owner_id,
            document_id,
            database_path=settings.database_path,
            storage_root=settings.storage_root,
        )
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        logger.exception("Document deletion failed for %s.", document_id)
        raise ApiError(
            503,
            "document_deletion_incomplete",
            "Document deletion is incomplete and can be retried.",
        ) from error

    return {
        "id": document_id,
        "status": "deleted",
        "removed_chunks": result["removed_chunks"],
    }
