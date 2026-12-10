import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from .workspace_service import DATABASE_PATH, database_connection, require_workspace


def _collection_record(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def create_collection(
    workspace_id: str,
    owner_id: str,
    name: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("A collection name is required.")

    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        collection_id = uuid4().hex
        try:
            connection.execute(
                """
                INSERT INTO collections (id, workspace_id, name, normalized_name)
                VALUES (?, ?, ?, ?)
                """,
                (collection_id, workspace_id, clean_name, clean_name.casefold()),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("A collection with that name already exists.") from error
        row = connection.execute(
            "SELECT * FROM collections WHERE id = ?",
            (collection_id,),
        ).fetchone()
        return _collection_record(row)


def list_collections(
    workspace_id: str,
    owner_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        rows = connection.execute(
            """
            SELECT c.*, COUNT(CASE WHEN d.deletion_state IS NULL THEN d.id END)
                AS document_count
            FROM collections AS c
            LEFT JOIN document_collections AS dc
                ON dc.collection_id = c.id AND dc.workspace_id = c.workspace_id
            LEFT JOIN documents AS d
                ON d.id = dc.document_id AND d.workspace_id = dc.workspace_id
            WHERE c.workspace_id = ?
            GROUP BY c.id
            ORDER BY c.name COLLATE NOCASE
            """,
            (workspace_id,),
        ).fetchall()
        return [_collection_record(row) for row in rows]


def rename_collection(
    workspace_id: str,
    owner_id: str,
    collection_id: str,
    name: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("A collection name is required.")
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        try:
            cursor = connection.execute(
                """
                UPDATE collections
                SET name = ?, normalized_name = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (clean_name, clean_name.casefold(), collection_id, workspace_id),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("A collection with that name already exists.") from error
        if cursor.rowcount == 0:
            raise LookupError("Collection was not found in this workspace.")
        row = connection.execute(
            "SELECT * FROM collections WHERE id = ? AND workspace_id = ?",
            (collection_id, workspace_id),
        ).fetchone()
        return _collection_record(row)


def delete_collection(
    workspace_id: str,
    owner_id: str,
    collection_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> None:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            "DELETE FROM collections WHERE id = ? AND workspace_id = ?",
            (collection_id, workspace_id),
        )
        if cursor.rowcount == 0:
            raise LookupError("Collection was not found in this workspace.")


def move_document(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    collection_id: str | None,
    *,
    database_path: Path = DATABASE_PATH,
) -> None:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        document = connection.execute(
            "SELECT id FROM documents WHERE id = ? AND workspace_id = ?",
            (document_id, workspace_id),
        ).fetchone()
        if document is None:
            raise LookupError("Document was not found in this workspace.")

        if collection_id is not None:
            collection = connection.execute(
                "SELECT id FROM collections WHERE id = ? AND workspace_id = ?",
                (collection_id, workspace_id),
            ).fetchone()
            if collection is None:
                raise LookupError("Collection was not found in this workspace.")

        connection.execute(
            "DELETE FROM document_collections WHERE document_id = ?",
            (document_id,),
        )
        if collection_id is not None:
            connection.execute(
                """
                INSERT INTO document_collections
                    (document_id, collection_id, workspace_id)
                VALUES (?, ?, ?)
                """,
                (document_id, collection_id, workspace_id),
            )


def documents_in_collection(
    workspace_id: str,
    owner_id: str,
    collection_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        collection = connection.execute(
            "SELECT id FROM collections WHERE id = ? AND workspace_id = ?",
            (collection_id, workspace_id),
        ).fetchone()
        if collection is None:
            raise LookupError("Collection was not found in this workspace.")
        rows = connection.execute(
            """
            SELECT d.*
            FROM documents AS d
            JOIN document_collections AS dc
                ON dc.document_id = d.id AND dc.workspace_id = d.workspace_id
            WHERE dc.collection_id = ? AND d.workspace_id = ?
            ORDER BY d.filename COLLATE NOCASE
            """,
            (collection_id, workspace_id),
        ).fetchall()
        return [_collection_record(row) for row in rows]


def collections_for_document(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        document = connection.execute(
            "SELECT id FROM documents WHERE id = ? AND workspace_id = ?",
            (document_id, workspace_id),
        ).fetchone()
        if document is None:
            raise LookupError("Document was not found in this workspace.")
        rows = connection.execute(
            """
            SELECT c.*
            FROM collections AS c
            JOIN document_collections AS dc
                ON dc.collection_id = c.id AND dc.workspace_id = c.workspace_id
            WHERE dc.document_id = ? AND dc.workspace_id = ?
            ORDER BY c.name COLLATE NOCASE
            """,
            (document_id, workspace_id),
        ).fetchall()
        return [_collection_record(row) for row in rows]


def rag_document_ids_for_collection(
    workspace_id: str,
    owner_id: str,
    collection_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> set[str]:
    documents = documents_in_collection(
        workspace_id,
        owner_id,
        collection_id,
        database_path=database_path,
    )
    return {
        str(document["rag_document_id"])
        for document in documents
        if document["status"] == "ready" and document["deletion_state"] is None
    }
