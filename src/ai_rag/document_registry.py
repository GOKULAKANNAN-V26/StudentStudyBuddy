import hashlib
import os
import sqlite3
from pathlib import Path
from time import time
from typing import Any
from uuid import uuid4

from .uploads import uploaded_document_id
from .upload_validation import validate_filename_and_size
from .workspace_service import (
    DATABASE_PATH,
    FILE_STORAGE_ROOT,
    PROCESSING_LEASE_SECONDS,
    database_connection,
    require_workspace,
)


def _record(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def _resolve_storage_path(storage_root: Path, relative_path: str) -> Path:
    root = storage_root.resolve()
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("Document storage path is outside the workspace root.") from error
    return path


def _persist_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        existing_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if existing_hash == hashlib.sha256(content).hexdigest():
            return
        raise OSError("Stored document content does not match its registry hash.")

    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary_path.write_bytes(content)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def reserve_document(
    workspace_id: str,
    owner_id: str,
    filename: str,
    content: bytes,
    *,
    database_path: Path = DATABASE_PATH,
    storage_root: Path = FILE_STORAGE_ROOT,
) -> tuple[dict[str, Any], bool]:
    safe_filename = Path(filename).name
    if not safe_filename or not content:
        raise ValueError("A filename and non-empty document are required.")

    content_hash = hashlib.sha256(content).hexdigest()
    rag_document_id = uploaded_document_id(safe_filename, content)
    validate_filename_and_size(safe_filename, len(content))
    file_type = Path(safe_filename).suffix.lstrip(".").upper()

    now = time()
    lease_token = uuid4().hex
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            """
            SELECT * FROM documents
            WHERE workspace_id = ? AND content_hash = ?
            """,
            (workspace_id, content_hash),
        ).fetchone()

        if existing is not None:
            record = _record(existing)
            if record["deletion_state"] is not None:
                raise ValueError("This document is already being deleted.")
            if record["status"] == "ready":
                should_process = False
            elif (
                record["status"] == "processing"
                and record["lease_expires_at"] is not None
                and record["lease_expires_at"] > now
            ):
                should_process = False
            else:
                connection.execute(
                    """
                    UPDATE documents
                    SET status = 'processing', error = NULL,
                        processing_token = ?, processing_started_at = ?,
                        lease_expires_at = ?
                    WHERE id = ? AND workspace_id = ?
                    """,
                    (
                        lease_token,
                        now,
                        now + PROCESSING_LEASE_SECONDS,
                        record["id"],
                        workspace_id,
                    ),
                )
                record["status"] = "processing"
                record["error"] = None
                record["processing_token"] = lease_token
                record["processing_started_at"] = now
                record["lease_expires_at"] = now + PROCESSING_LEASE_SECONDS
                should_process = True
        else:
            document_id = uuid4().hex
            relative_path = Path(workspace_id) / content_hash
            connection.execute(
                """
                INSERT INTO documents (
                    id, workspace_id, content_hash, rag_document_id, filename,
                    file_type, file_size, storage_path, status, processing_token,
                    processing_started_at, lease_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'processing', ?, ?, ?)
                """,
                (
                    document_id,
                    workspace_id,
                    content_hash,
                    rag_document_id,
                    safe_filename,
                    file_type,
                    len(content),
                    str(relative_path),
                    lease_token,
                    now,
                    now + PROCESSING_LEASE_SECONDS,
                ),
            )
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            record = _record(row)
            should_process = True

    if should_process or record["status"] == "ready":
        file_path = _resolve_storage_path(storage_root, record["storage_path"])
        try:
            _persist_file(file_path, content)
        except OSError as error:
            if should_process or record["status"] == "ready":
                update_document_status(
                    workspace_id,
                    owner_id,
                    record["id"],
                    "failed",
                    error=str(error),
                    lease_token=lease_token if should_process else None,
                    database_path=database_path,
                )
            raise
    return record, should_process


def list_documents(
    workspace_id: str,
    owner_id: str,
    *,
    search: str = "",
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        if search.strip():
            rows = connection.execute(
                """
                SELECT * FROM documents
                WHERE workspace_id = ? AND instr(lower(filename), lower(?)) > 0
                ORDER BY created_at DESC, filename COLLATE NOCASE
                """,
                (workspace_id, search.strip()),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM documents
                WHERE workspace_id = ?
                ORDER BY created_at DESC, filename COLLATE NOCASE
                """,
                (workspace_id,),
            ).fetchall()
        return [_record(row) for row in rows]


def get_document(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ? AND workspace_id = ?",
            (document_id, workspace_id),
        ).fetchone()
        if row is None:
            raise LookupError("Document was not found in this workspace.")
        return _record(row)


def update_document_status(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    status: str,
    *,
    chunk_count: int | None = None,
    error: str | None = None,
    lease_token: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    if status not in {"processing", "ready", "failed"}:
        raise ValueError("Invalid document processing status.")
    if chunk_count is not None and chunk_count < 0:
        raise ValueError("Chunk count cannot be negative.")

    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        row = connection.execute(
            "SELECT id FROM documents WHERE id = ? AND workspace_id = ?",
            (document_id, workspace_id),
        ).fetchone()
        if row is None:
            raise LookupError("Document was not found in this workspace.")

        if status == "ready":
            lease_clause = " AND processing_token = ?" if lease_token else ""
            parameters: tuple[Any, ...] = (
                chunk_count or 0,
                document_id,
                workspace_id,
            )
            if lease_token:
                parameters += (lease_token,)
            cursor = connection.execute(
                f"""
                UPDATE documents
                SET status = 'ready', chunk_count = ?, error = NULL,
                    indexed_at = CURRENT_TIMESTAMP, processing_token = NULL,
                    processing_started_at = NULL, lease_expires_at = NULL
                WHERE id = ? AND workspace_id = ?
                {lease_clause}
                """,
                parameters,
            )
            if lease_token and cursor.rowcount == 0:
                raise RuntimeError("The document processing lease is no longer active.")
        elif status == "failed":
            lease_clause = " AND processing_token = ?" if lease_token else ""
            parameters = (
                error or "Document processing failed.",
                document_id,
                workspace_id,
            )
            if lease_token:
                parameters += (lease_token,)
            cursor = connection.execute(
                f"""
                UPDATE documents
                SET status = 'failed', error = ?, processing_token = NULL,
                    processing_started_at = NULL, lease_expires_at = NULL
                WHERE id = ? AND workspace_id = ?
                {lease_clause}
                """,
                parameters,
            )
            if lease_token and cursor.rowcount == 0:
                raise RuntimeError("The document processing lease is no longer active.")
        else:
            connection.execute(
                """
                UPDATE documents SET status = 'processing', error = NULL
                WHERE id = ? AND workspace_id = ?
                """,
                (document_id, workspace_id),
            )

        updated = connection.execute(
            "SELECT * FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        return _record(updated)


def renew_processing_lease(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    lease_token: str,
    *,
    database_path: Path = DATABASE_PATH,
    lease_seconds: int = PROCESSING_LEASE_SECONDS,
) -> bool:
    now = time()
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE documents
            SET lease_expires_at = ?
            WHERE id = ? AND workspace_id = ? AND status = 'processing'
                AND processing_token = ? AND deletion_state IS NULL
            """,
            (
                now + lease_seconds,
                document_id,
                workspace_id,
                lease_token,
            ),
        )
        return cursor.rowcount == 1


def mark_expired_processing_documents(
    workspace_id: str,
    owner_id: str,
    *,
    database_path: Path = DATABASE_PATH,
    now: float | None = None,
) -> int:
    current_time = time() if now is None else now
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE documents
            SET status = 'failed',
                error = 'Processing lease expired. Retry this upload.',
                processing_token = NULL, processing_started_at = NULL,
                lease_expires_at = NULL
            WHERE workspace_id = ? AND status = 'processing'
                AND deletion_state IS NULL
                AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
            """,
            (workspace_id, current_time),
        )
        return cursor.rowcount


def begin_document_deletion(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        row = connection.execute(
            """
            SELECT * FROM documents
            WHERE id = ? AND workspace_id = ?
            """,
            (document_id, workspace_id),
        ).fetchone()
        if row is None:
            return None
        if row["deletion_state"] is None:
            connection.execute(
                """
                UPDATE documents
                SET deletion_state = 'deleting', deletion_step = 'started',
                    deletion_error = NULL, processing_token = NULL,
                    processing_started_at = NULL, lease_expires_at = NULL
                WHERE id = ? AND workspace_id = ?
                """,
                (document_id, workspace_id),
            )
        updated = connection.execute(
            """
            SELECT * FROM documents WHERE id = ? AND workspace_id = ?
            """,
            (document_id, workspace_id),
        ).fetchone()
        return _record(updated)


def update_document_deletion(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    step: str | None = None,
    error: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> None:
    allowed_steps = {"started", "vectors_removed", "file_removed"}
    if step is not None and step not in allowed_steps:
        raise ValueError("Invalid document deletion step.")
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE documents
            SET deletion_step = COALESCE(?, deletion_step), deletion_error = ?
            WHERE id = ? AND workspace_id = ? AND deletion_state = 'deleting'
            """,
            (step, error, document_id, workspace_id),
        )
        if cursor.rowcount == 0:
            raise LookupError("Document deletion operation was not found.")


def complete_document_deletion(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> bool:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            DELETE FROM documents
            WHERE id = ? AND workspace_id = ? AND deletion_state = 'deleting'
            """,
            (document_id, workspace_id),
        )
        return cursor.rowcount == 1


def delete_document_original(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
    storage_root: Path = FILE_STORAGE_ROOT,
) -> bool:
    file_path = document_storage_path(
        workspace_id,
        owner_id,
        document_id,
        database_path=database_path,
        storage_root=storage_root,
    )
    if not file_path.is_file():
        return False
    file_path.unlink()
    return True


def document_storage_path(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
    storage_root: Path = FILE_STORAGE_ROOT,
) -> Path:
    document = get_document(
        workspace_id,
        owner_id,
        document_id,
        database_path=database_path,
    )
    return _resolve_storage_path(storage_root, document["storage_path"])
