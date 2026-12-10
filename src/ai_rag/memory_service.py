import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

from .agent import MODEL_NAME
from .workspace_service import DATABASE_PATH, database_connection, require_workspace

MEMORY_CATEGORIES = (
    "saved_knowledge",
    "learning_preference",
    "project_context",
    "conversation_summary",
)


def _memory_record(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    record["source"] = json.loads(record.pop("source_json"))
    return record


def create_memory(
    workspace_id: str,
    owner_id: str,
    category: str,
    content: str,
    *,
    source: dict[str, Any] | None = None,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    clean_content = content.strip()
    if category not in MEMORY_CATEGORIES:
        raise ValueError("Choose a supported memory category.")
    if not clean_content:
        raise ValueError("Memory content cannot be empty.")

    memory_id = uuid4().hex
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        connection.execute(
            """
            INSERT INTO memories (id, workspace_id, category, content, source_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                workspace_id,
                category,
                clean_content,
                json.dumps(source or {}, ensure_ascii=False),
            ),
        )
        row = connection.execute(
            "SELECT * FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        return _memory_record(row)


def list_memories(
    workspace_id: str,
    owner_id: str,
    *,
    category: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    if category is not None and category not in MEMORY_CATEGORIES:
        raise ValueError("Choose a supported memory category.")
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        if category is None:
            rows = connection.execute(
                """
                SELECT * FROM memories WHERE workspace_id = ?
                ORDER BY updated_at DESC
                """,
                (workspace_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM memories
                WHERE workspace_id = ? AND category = ?
                ORDER BY updated_at DESC
                """,
                (workspace_id, category),
            ).fetchall()
        return [_memory_record(row) for row in rows]


def update_memory(
    workspace_id: str,
    owner_id: str,
    memory_id: str,
    *,
    category: str,
    content: str,
    source: dict[str, Any] | None = None,
    database_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    clean_content = content.strip()
    if category not in MEMORY_CATEGORIES:
        raise ValueError("Choose a supported memory category.")
    if not clean_content:
        raise ValueError("Memory content cannot be empty.")

    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            """
            UPDATE memories
            SET category = ?, content = ?, source_json = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND workspace_id = ?
            """,
            (
                category,
                clean_content,
                json.dumps(source or {}, ensure_ascii=False),
                memory_id,
                workspace_id,
            ),
        )
        if cursor.rowcount == 0:
            raise LookupError("Memory was not found in this workspace.")
        row = connection.execute(
            "SELECT * FROM memories WHERE id = ? AND workspace_id = ?",
            (memory_id, workspace_id),
        ).fetchone()
        return _memory_record(row)


def delete_memory(
    workspace_id: str,
    owner_id: str,
    memory_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> None:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        cursor = connection.execute(
            "DELETE FROM memories WHERE id = ? AND workspace_id = ?",
            (memory_id, workspace_id),
        )
        if cursor.rowcount == 0:
            raise LookupError("Memory was not found in this workspace.")


def relevant_memories(
    workspace_id: str,
    owner_id: str,
    query: str,
    *,
    limit: int = 5,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    if limit < 1:
        return []
    memories = list_memories(
        workspace_id,
        owner_id,
        database_path=database_path,
    )
    query_terms = set(re.findall(r"[^\W_]+", query.casefold()))
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for memory in memories:
        memory_terms = set(
            re.findall(r"[^\W_]+", memory["content"].casefold())
        )
        score = len(query_terms & memory_terms)
        is_preference = memory["category"] == "learning_preference"
        if score or is_preference:
            ranked.append((int(is_preference), score, memory))
    ranked.sort(
        key=lambda item: (item[0], item[1], item[2]["updated_at"]),
        reverse=True,
    )
    return [memory for _, _, memory in ranked[:limit]]


def suggest_memory(messages: list[dict[str, str]]) -> str | None:
    transcript = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in messages[-12:]
        if message.get("role") in {"user", "assistant"}
    )
    if not transcript.strip():
        return None

    model = init_chat_model(model=MODEL_NAME)
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Review the conversation and suggest at most one concise, "
                    "durable memory that would help future study sessions. "
                    "Prefer explicit user preferences, long-term goals, or "
                    "important project context. Do not infer sensitive traits or "
                    "treat document facts as user preferences. If nothing is "
                    "worth remembering, reply exactly: NO_SUGGESTION. This is "
                    "only a suggestion; never claim it has been saved."
                )
            ),
            HumanMessage(content=f"Conversation:\n{transcript}"),
        ]
    )
    content = response.content
    if isinstance(content, str):
        suggestion = content.strip()
    elif isinstance(content, list):
        suggestion = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ).strip()
    else:
        suggestion = ""
    if not suggestion or suggestion == "NO_SUGGESTION":
        return None
    return suggestion


def get_preference(
    workspace_id: str,
    owner_id: str,
    key: str,
    *,
    default: str = "",
    database_path: Path = DATABASE_PATH,
) -> str:
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        row = connection.execute(
            """
            SELECT value FROM user_preferences
            WHERE workspace_id = ? AND key = ?
            """,
            (workspace_id, key),
        ).fetchone()
        return str(row["value"]) if row else default


def set_preference(
    workspace_id: str,
    owner_id: str,
    key: str,
    value: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> None:
    if not key.strip():
        raise ValueError("Preference key cannot be empty.")
    with database_connection(database_path) as connection:
        require_workspace(connection, workspace_id, owner_id)
        connection.execute(
            """
            INSERT INTO user_preferences (workspace_id, key, value)
            VALUES (?, ?, ?)
            ON CONFLICT (workspace_id, key) DO UPDATE SET
                value = excluded.value, updated_at = CURRENT_TIMESTAMP
            """,
            (workspace_id, key.strip(), value),
        )
