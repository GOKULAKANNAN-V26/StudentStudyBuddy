from collections.abc import Callable
import logging
from pathlib import Path
from time import monotonic
from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from .agent import StudyAnswer, answer_question
from .collection_service import rag_document_ids_for_collection
from .document_registry import (
    begin_document_deletion,
    complete_document_deletion,
    delete_document_original,
    get_document,
    list_documents,
    mark_expired_processing_documents,
    renew_processing_lease,
    reserve_document,
    update_document_deletion,
    update_document_status,
)
from .indexing import create_embeddings
from .memory_service import relevant_memories
from .study_library import (
    chunk_study_documents,
    index_chunks,
    load_study_vector_store,
    remove_document_chunks,
    study_index_path,
)
from .upload_validation import get_upload_limits
from .tools import retrieve_study_sources
from .uploads import parse_uploaded_file
from .vector_index_lock import vector_index_lock
from .workspace_service import (
    DATABASE_PATH,
    FILE_STORAGE_ROOT,
    PROCESSING_LEASE_SECONDS,
    get_workspace,
)

logger = logging.getLogger(__name__)


def workspace_index_path(
    workspace_id: str,
    owner_id: str,
    *,
    database_path: Path = DATABASE_PATH,
) -> Path:
    get_workspace(workspace_id, owner_id, database_path=database_path)
    return study_index_path(workspace_id)


def ingest_document(
    workspace_id: str,
    owner_id: str,
    filename: str,
    content: bytes,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
    database_path: Path = DATABASE_PATH,
    storage_root: Path = FILE_STORAGE_ROOT,
) -> tuple[dict[str, Any], bool]:
    started_at = monotonic()
    limits = get_upload_limits()
    deadline = started_at + limits.max_processing_seconds
    documents = parse_uploaded_file(
        filename,
        content,
        limits=limits,
        deadline=deadline,
    )
    record, should_process = reserve_document(
        workspace_id,
        owner_id,
        filename,
        content,
        database_path=database_path,
        storage_root=storage_root,
    )
    if not should_process:
        return record, False

    index_path = workspace_index_path(
        workspace_id,
        owner_id,
        database_path=database_path,
    )
    lease_token = str(record["processing_token"])
    vector_store: InMemoryVectorStore | None = None
    with vector_index_lock(index_path):
        try:
            current_record = get_document(
                workspace_id,
                owner_id,
                record["id"],
                database_path=database_path,
            )
            if (
                current_record["processing_token"] != lease_token
                or current_record["deletion_state"] is not None
            ):
                raise RuntimeError("The document processing lease is no longer active.")

            for document in documents:
                document.metadata["document_id"] = record["rag_document_id"]
            chunks = chunk_study_documents(documents)
            if not chunks:
                raise ValueError("No searchable text was produced from this document.")

            vector_store = load_study_vector_store(index_path, "RETRIEVAL_DOCUMENT")
            if vector_store is None:
                vector_store = InMemoryVectorStore(
                    create_embeddings("RETRIEVAL_DOCUMENT")
                )

            def report_progress(current: int, total: int) -> None:
                if not renew_processing_lease(
                    workspace_id,
                    owner_id,
                    record["id"],
                    lease_token,
                    database_path=database_path,
                    lease_seconds=PROCESSING_LEASE_SECONDS,
                ):
                    raise RuntimeError(
                        "The document processing lease is no longer active."
                    )
                if progress_callback:
                    progress_callback(current, total)

            index_chunks(
                chunks,
                vector_store,
                index_path,
                progress_callback=report_progress,
                deadline=deadline,
            )
            record = update_document_status(
                workspace_id,
                owner_id,
                record["id"],
                "ready",
                chunk_count=len(chunks),
                lease_token=lease_token,
                database_path=database_path,
            )
        except Exception as error:
            if vector_store is not None:
                remove_document_chunks(
                    vector_store,
                    record["rag_document_id"],
                    index_path,
                )
            try:
                update_document_status(
                    workspace_id,
                    owner_id,
                    record["id"],
                    "failed",
                    error=str(error),
                    lease_token=lease_token,
                    database_path=database_path,
                )
            except RuntimeError:
                logger.warning(
                    "Could not mark document %s failed because its lease changed.",
                    record["id"],
                )
            raise
    return record, True


def _query_store(
    workspace_id: str,
    owner_id: str,
    *,
    collection_id: str | None = None,
    document_id: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> InMemoryVectorStore | None:
    if collection_id is not None and document_id is not None:
        raise ValueError("Choose either a collection or a document scope.")

    documents = list_documents(
        workspace_id,
        owner_id,
        database_path=database_path,
    )
    ready_documents = [
        document
        for document in documents
        if document["status"] == "ready" and document["deletion_state"] is None
    ]
    if collection_id is not None:
        rag_document_ids = rag_document_ids_for_collection(
            workspace_id,
            owner_id,
            collection_id,
            database_path=database_path,
        )
    elif document_id is not None:
        selected = get_document(
            workspace_id,
            owner_id,
            document_id,
            database_path=database_path,
        )
        rag_document_ids = (
            {str(selected["rag_document_id"])}
            if selected["status"] == "ready"
            and selected["deletion_state"] is None
            else set()
        )
    else:
        rag_document_ids = {
            str(document["rag_document_id"]) for document in ready_documents
        }

    index_path = workspace_index_path(
        workspace_id,
        owner_id,
        database_path=database_path,
    )
    vector_store = load_study_vector_store(index_path, "RETRIEVAL_QUERY")
    if vector_store is None:
        return None

    filtered_store = InMemoryVectorStore(create_embeddings("RETRIEVAL_QUERY"))
    filtered_store.store = {
        chunk_id: item
        for chunk_id, item in vector_store.store.items()
        if item.get("metadata", {}).get("document_id") in rag_document_ids
    }
    return filtered_store


def search_knowledge(
    workspace_id: str,
    owner_id: str,
    query: str,
    *,
    collection_id: str | None = None,
    document_id: str | None = None,
    limit: int = 6,
    database_path: Path = DATABASE_PATH,
) -> list[Document]:
    vector_store = _query_store(
        workspace_id,
        owner_id,
        collection_id=collection_id,
        document_id=document_id,
        database_path=database_path,
    )
    if vector_store is None:
        return []
    return retrieve_study_sources(vector_store, query, limit=limit)


def answer_in_workspace(
    workspace_id: str,
    owner_id: str,
    query: str,
    academic_level: str,
    *,
    history: list[dict[str, str]] | None = None,
    collection_id: str | None = None,
    document_id: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> StudyAnswer:
    vector_store = _query_store(
        workspace_id,
        owner_id,
        collection_id=collection_id,
        document_id=document_id,
        database_path=database_path,
    )
    if vector_store is None:
        vector_store = InMemoryVectorStore(create_embeddings("RETRIEVAL_QUERY"))

    memories = relevant_memories(
        workspace_id,
        owner_id,
        query,
        database_path=database_path,
    )
    contextual_history = list(history or [])
    if memories:
        memory_lines = "\n".join(
            f"- ({memory['category']}) {memory['content']}"
            for memory in memories
        )
        contextual_history.extend(
            [
                {
                    "role": "user",
                    "content": (
                        "Approved workspace memories for personalization only. "
                        "These are not document excerpts and must not receive "
                        f"document citations:\n{memory_lines}"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "I will use approved memories only as relevant context, "
                        "not as cited document evidence."
                    ),
                },
            ]
        )
    return answer_question(
        query,
        vector_store,
        academic_level,
        history=contextual_history,
    )


def delete_workspace_document(
    workspace_id: str,
    owner_id: str,
    document_id: str,
    *,
    database_path: Path = DATABASE_PATH,
    storage_root: Path = FILE_STORAGE_ROOT,
) -> dict[str, Any]:
    index_path = workspace_index_path(
        workspace_id,
        owner_id,
        database_path=database_path,
    )
    with vector_index_lock(index_path):
        document = begin_document_deletion(
            workspace_id,
            owner_id,
            document_id,
            database_path=database_path,
        )
        if document is None:
            get_workspace(workspace_id, owner_id, database_path=database_path)
            return {
                "id": document_id,
                "already_deleted": True,
                "removed_chunks": 0,
            }

        removed_chunks = 0
        try:
            vector_store = load_study_vector_store(index_path, "RETRIEVAL_QUERY")
            if vector_store is not None:
                removed_chunks = remove_document_chunks(
                    vector_store,
                    document["rag_document_id"],
                    index_path,
                )
            update_document_deletion(
                workspace_id,
                owner_id,
                document_id,
                step="vectors_removed",
                database_path=database_path,
            )

            delete_document_original(
                workspace_id,
                owner_id,
                document_id,
                database_path=database_path,
                storage_root=storage_root,
            )
            update_document_deletion(
                workspace_id,
                owner_id,
                document_id,
                step="file_removed",
                database_path=database_path,
            )
            complete_document_deletion(
                workspace_id,
                owner_id,
                document_id,
                database_path=database_path,
            )
        except Exception as error:
            try:
                update_document_deletion(
                    workspace_id,
                    owner_id,
                    document_id,
                    error=str(error),
                    database_path=database_path,
                )
            except (LookupError, OSError):
                logger.exception(
                    "Failed to persist deletion error for document %s.",
                    document_id,
                )
            raise

        document["removed_chunks"] = removed_chunks
        return document


def reconcile_workspace_documents(
    workspace_id: str,
    owner_id: str,
    *,
    database_path: Path = DATABASE_PATH,
    storage_root: Path = FILE_STORAGE_ROOT,
) -> list[str]:
    """Recover expired uploads and resume recoverable document deletions."""
    mark_expired_processing_documents(
        workspace_id,
        owner_id,
        database_path=database_path,
    )
    issues: list[str] = []
    for document in list_documents(
        workspace_id,
        owner_id,
        database_path=database_path,
    ):
        if document["deletion_state"] != "deleting":
            continue
        try:
            delete_workspace_document(
                workspace_id,
                owner_id,
                document["id"],
                database_path=database_path,
                storage_root=storage_root,
            )
        except (OSError, RuntimeError, ValueError):
            issues.append(
                f"{document['filename']}: "
                f"{document['deletion_error'] or 'deletion recovery is pending'}"
            )
    return issues
