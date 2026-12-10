import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from .workspace_service import DATABASE_PATH, database_connection, require_workspace


def _message_record(row: sqlite3.Row) -> dict[str, Any]:
    message = dict(row)
    message["sources"] = json.loads(message.pop("sources_json"))
    return message


def create_conversation(
    workspace_id: str,
    owner_id: str,
    title: str = "New chat",
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    conversation_id = uuid4().hex
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        connection.execute(
            """
            INSERT INTO conversations (id, workspace_id, title)
            VALUES (?, ?, ?)
            """,
            (conversation_id, workspace_id, title.strip() or "New chat"),
        )
        row = connection.execute(
            "SELECT * FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        return dict(row)


def list_conversations(
    workspace_id: str,
    owner_id: str,
    *,
    search: str = "",
    limit: int = 100,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    if limit < 1:
        return []
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        if search.strip():
            rows = connection.execute(
                """
                SELECT DISTINCT c.*
                FROM conversations AS c
                LEFT JOIN messages AS m
                    ON m.conversation_id = c.id AND m.workspace_id = c.workspace_id
                WHERE c.workspace_id = ?
                    AND (
                        instr(lower(c.title), lower(?)) > 0
                        OR instr(lower(COALESCE(m.content, '')), lower(?)) > 0
                    )
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (workspace_id, search.strip(), search.strip(), limit),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM conversations
                WHERE workspace_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (workspace_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]


def get_conversation(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        row = connection.execute(
            """
            SELECT * FROM conversations
            WHERE id = ? AND workspace_id = ?
            """,
            (conversation_id, workspace_id),
        ).fetchone()
        if row is None:
            raise LookupError("Conversation was not found in this workspace.")
        return dict(row)


def rename_conversation(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
    title: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Conversation title cannot be empty.")
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND workspace_id = ?
            """,
            (clean_title, conversation_id, workspace_id),
        )
        if cursor.rowcount == 0:
            raise LookupError("Conversation was not found in this workspace.")
        row = connection.execute(
            """
            SELECT * FROM conversations
            WHERE id = ? AND workspace_id = ?
            """,
            (conversation_id, workspace_id),
        ).fetchone()
        return dict(row)


def delete_conversation(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> None:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ? AND workspace_id = ?",
            (conversation_id, workspace_id),
        )
        if cursor.rowcount == 0:
            raise LookupError("Conversation was not found in this workspace.")


def list_messages(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        exists = connection.execute(
            """
            SELECT id FROM conversations
            WHERE id = ? AND workspace_id = ?
            """,
            (conversation_id, workspace_id),
        ).fetchone()
        if exists is None:
            raise LookupError("Conversation was not found in this workspace.")
        rows = connection.execute(
            """
            SELECT * FROM messages
            WHERE conversation_id = ? AND workspace_id = ?
            ORDER BY created_at, rowid
            """,
            (conversation_id, workspace_id),
        ).fetchall()
        return [_message_record(row) for row in rows]


def append_message(
    workspace_id: str,
    owner_id: str,
    conversation_id: str,
    role: str,
    content: str,
    *,
    sources: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    if role not in {"user", "assistant"}:
        raise ValueError("Message role must be user or assistant.")
    message_id = uuid4().hex
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        conversation = connection.execute(
            """
            SELECT title FROM conversations
            WHERE id = ? AND workspace_id = ?
            """,
            (conversation_id, workspace_id),
        ).fetchone()
        if conversation is None:
            raise LookupError("Conversation was not found in this workspace.")
        connection.execute(
            """
            INSERT INTO messages (
                id, conversation_id, workspace_id, role, content,
                sources_json, prompt
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                conversation_id,
                workspace_id,
                role,
                content,
                json.dumps(sources or [], ensure_ascii=False),
                prompt,
            ),
        )
        if role == "user" and conversation["title"] == "New chat":
            title = content.strip().replace("\n", " ")[:64] or "New chat"
            connection.execute(
                """
                UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND workspace_id = ?
                """,
                (title, conversation_id, workspace_id),
            )
        else:
            connection.execute(
                """
                UPDATE conversations SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND workspace_id = ?
                """,
                (conversation_id, workspace_id),
            )
        row = connection.execute(
            "SELECT * FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        return _message_record(row)


def replace_assistant_message(
    workspace_id: str,
    owner_id: str,
    message_id: str,
    content: str,
    *,
    sources: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE messages
            SET content = ?, sources_json = ?, prompt = ?, feedback = NULL
            WHERE id = ? AND workspace_id = ? AND role = 'assistant'
            """,
            (
                content,
                json.dumps(sources or [], ensure_ascii=False),
                prompt,
                message_id,
                workspace_id,
            ),
        )
        if cursor.rowcount == 0:
            raise LookupError("Assistant message was not found in this workspace.")
        conversation = connection.execute(
            "SELECT conversation_id FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        connection.execute(
            """
            UPDATE conversations SET updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND workspace_id = ?
            """,
            (conversation["conversation_id"], workspace_id),
        )
        row = connection.execute(
            "SELECT * FROM messages WHERE id = ? AND workspace_id = ?",
            (message_id, workspace_id),
        ).fetchone()
        return _message_record(row)


def set_message_feedback(
    workspace_id: str,
    owner_id: str,
    message_id: str,
    feedback: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> None:
    if feedback not in {"positive", "negative"}:
        raise ValueError("Feedback must be positive or negative.")
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE messages SET feedback = ?
            WHERE id = ? AND workspace_id = ? AND role = 'assistant'
            """,
            (feedback, message_id, workspace_id),
        )
        if cursor.rowcount == 0:
            raise LookupError("Assistant message was not found in this workspace.")
