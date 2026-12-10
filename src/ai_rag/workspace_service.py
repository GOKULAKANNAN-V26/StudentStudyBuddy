import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator
from uuid import uuid4

from .filereader import PROJECT_ROOT

SECOND_BRAIN_ROOT = PROJECT_ROOT / ".ai_rag" / "second_brain"
DATABASE_PATH = SECOND_BRAIN_ROOT / "metadata.sqlite3"
FILE_STORAGE_ROOT = SECOND_BRAIN_ROOT / "files"
LOCAL_OWNER_ID = "local-personal"
_SCHEMA_VERSION = 2
PROCESSING_LEASE_SECONDS = 15 * 60


@contextmanager
def database_connection(
    database_path: Path = DATABASE_PATH,
) -> Generator[sqlite3.Connection, None, None]:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(database_path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        _ensure_schema(connection)
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _ensure_schema(connection: sqlite3.Connection) -> None:
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version > _SCHEMA_VERSION:
        raise RuntimeError(
            "The Second Brain database was created by a newer application version."
        )
    if current_version == _SCHEMA_VERSION:
        return

    connection.executescript(
        """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS workspaces (
            id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('personal')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (owner_id, kind)
        );

        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            content_hash TEXT NOT NULL,
            rag_document_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            file_size INTEGER NOT NULL CHECK (file_size >= 0),
            storage_path TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
            chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
            error TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            indexed_at TEXT,
            processing_token TEXT,
            processing_started_at REAL,
            lease_expires_at REAL,
            deletion_state TEXT,
            deletion_step TEXT,
            deletion_error TEXT,
            UNIQUE (workspace_id, content_hash),
            UNIQUE (workspace_id, rag_document_id),
            UNIQUE (id, workspace_id)
        );

        CREATE TABLE IF NOT EXISTS collections (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (workspace_id, normalized_name),
            UNIQUE (id, workspace_id)
        );

        CREATE TABLE IF NOT EXISTS document_collections (
            document_id TEXT NOT NULL,
            collection_id TEXT NOT NULL,
            workspace_id TEXT NOT NULL,
            PRIMARY KEY (document_id, collection_id),
            FOREIGN KEY (document_id, workspace_id)
                REFERENCES documents(id, workspace_id) ON DELETE CASCADE,
            FOREIGN KEY (collection_id, workspace_id)
                REFERENCES collections(id, workspace_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (id, workspace_id)
        );

        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            workspace_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            sources_json TEXT NOT NULL DEFAULT '[]',
            prompt TEXT,
            feedback TEXT CHECK (feedback IN ('positive', 'negative') OR feedback IS NULL),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (conversation_id, workspace_id)
                REFERENCES conversations(id, workspace_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            category TEXT NOT NULL CHECK (
                category IN (
                    'saved_knowledge',
                    'learning_preference',
                    'project_context',
                    'conversation_summary'
                )
            ),
            content TEXT NOT NULL,
            source_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS user_preferences (
            workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (workspace_id, key)
        );

        CREATE INDEX IF NOT EXISTS documents_workspace_status
            ON documents (workspace_id, status);
        CREATE INDEX IF NOT EXISTS conversations_workspace_updated
            ON conversations (workspace_id, updated_at DESC);
        CREATE INDEX IF NOT EXISTS messages_conversation_created
            ON messages (conversation_id, created_at);
        CREATE INDEX IF NOT EXISTS memories_workspace_category
            ON memories (workspace_id, category, updated_at DESC);
        """
    )
    document_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(documents)").fetchall()
    }
    new_columns = {
        "processing_token": "TEXT",
        "processing_started_at": "REAL",
        "lease_expires_at": "REAL",
        "deletion_state": "TEXT",
        "deletion_step": "TEXT",
        "deletion_error": "TEXT",
    }
    for column, column_type in new_columns.items():
        if column not in document_columns:
            connection.execute(
                f"ALTER TABLE documents ADD COLUMN {column} {column_type}"
            )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS documents_workspace_lease "
        "ON documents (workspace_id, status, lease_expires_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS documents_workspace_deletion "
        "ON documents (workspace_id, deletion_state)"
    )
    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
    connection.commit()


def require_workspace(
    connection: sqlite3.Connection,
    workspace_id: str,
    owner_id: str,
) -> sqlite3.Row:
    workspace = connection.execute(
        "SELECT * FROM workspaces WHERE id = ? AND owner_id = ?",
        (workspace_id, owner_id),
    ).fetchone()
    if workspace is None:
        raise PermissionError("Workspace is unavailable to this owner.")
    return workspace


def get_personal_workspace(
    owner_id: str = LOCAL_OWNER_ID,
    *,
    name: str = "Personal Study Space",
    database_path: Path = DATABASE_PATH,
) -> dict[str, str]:
    if not owner_id.strip():
        raise ValueError("A workspace owner identifier is required.")

    with database_connection(database_path) as connection:
        connection.execute("INSERT OR IGNORE INTO users (id) VALUES (?)", (owner_id,))
        workspace = connection.execute(
            "SELECT * FROM workspaces WHERE owner_id = ? AND kind = 'personal'",
            (owner_id,),
        ).fetchone()
        if workspace is None:
            workspace_id = uuid4().hex
            connection.execute(
                """
                INSERT INTO workspaces (id, owner_id, name, kind)
                VALUES (?, ?, ?, 'personal')
                """,
                (workspace_id, owner_id, name),
            )
            workspace = connection.execute(
                "SELECT * FROM workspaces WHERE id = ?",
                (workspace_id,),
            ).fetchone()
        return dict(workspace)


def get_workspace(
    workspace_id: str,
    owner_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, str]:
    with database_connection(database_path) as connection:
        return dict(require_workspace(connection, workspace_id, owner_id))
