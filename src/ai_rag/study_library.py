import hashlib
import logging
import os
import re
import shutil
from pathlib import Path
from time import monotonic, sleep
from typing import Callable, Literal
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .filereader import PROJECT_ROOT
from .indexing import (
    EMBEDDING_BATCH_SIZE,
    RATE_LIMIT_REQUESTS_PER_MINUTE,
    RATE_LIMIT_WINDOW_SECONDS,
    create_embeddings,
)
from .vector_index_lock import vector_index_lock

STUDY_LIBRARY_ROOT = PROJECT_ROOT / ".ai_rag" / "study_sessions"
logger = logging.getLogger(__name__)


class VectorIndexCorruptionError(RuntimeError):
    """Raised when neither the primary index nor its backup can be loaded."""


def _backup_path(index_path: Path) -> Path:
    return index_path.with_suffix(f"{index_path.suffix}.bak")


def _temporary_path(index_path: Path) -> Path:
    return index_path.with_name(f".{index_path.name}.{uuid4().hex}.tmp")


def _sync_file(path: Path) -> None:
    with path.open("rb+") as file_handle:
        file_handle.flush()
        os.fsync(file_handle.fileno())


def _sync_directory(path: Path) -> None:
    try:
        directory_fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory_fd)
    except OSError:
        logger.debug("Directory synchronization is unavailable for %s", path)
    finally:
        os.close(directory_fd)


def _load_validated_index(
    index_path: Path,
    embeddings,
) -> InMemoryVectorStore:
    try:
        vector_store = InMemoryVectorStore.load(str(index_path), embeddings)
        if not isinstance(vector_store.store, dict):
            raise ValueError("Vector index root must be a document mapping.")
        return vector_store
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise VectorIndexCorruptionError(
            f"Vector index is invalid: {index_path}"
        ) from error


def _copy_validated_index(
    source_path: Path,
    destination_path: Path,
    embeddings,
) -> InMemoryVectorStore:
    temporary_path = _temporary_path(destination_path)
    try:
        shutil.copyfile(source_path, temporary_path)
        _sync_file(temporary_path)
        vector_store = _load_validated_index(temporary_path, embeddings)
        os.replace(temporary_path, destination_path)
        _sync_directory(destination_path.parent)
        return vector_store
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _recover_index(
    index_path: Path,
    embeddings,
    primary_error: Exception | None,
) -> InMemoryVectorStore:
    backup_path = _backup_path(index_path)
    if not backup_path.is_file():
        if primary_error is not None:
            raise VectorIndexCorruptionError(
                f"Vector index has no valid backup: {index_path}"
            ) from primary_error
        raise VectorIndexCorruptionError(
            f"Vector index and its backup are missing: {index_path}"
        )

    try:
        backup_store = _load_validated_index(backup_path, embeddings)
    except VectorIndexCorruptionError as backup_error:
        raise VectorIndexCorruptionError(
            f"Neither vector index nor backup is valid: {index_path}"
        ) from backup_error

    _copy_validated_index(backup_path, index_path, embeddings)
    logger.warning(
        "Recovered vector index %s from its validated backup %s",
        index_path,
        backup_path,
    )
    return backup_store


def save_vector_store(
    vector_store: InMemoryVectorStore,
    index_path: Path,
    *,
    preserve_previous: bool = True,
) -> None:
    """Persist the existing LangChain JSON format using a validated atomic swap."""
    with vector_index_lock(index_path):
        index_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path = _backup_path(index_path)
        if index_path.is_file():
            _load_validated_index(index_path, vector_store.embeddings)

        temporary_path = _temporary_path(index_path)
        backup_temporary_path = _temporary_path(backup_path)
        try:
            vector_store.dump(str(temporary_path))
            _sync_file(temporary_path)
            _load_validated_index(temporary_path, vector_store.embeddings)

            if preserve_previous and index_path.is_file():
                shutil.copyfile(index_path, backup_temporary_path)
                _sync_file(backup_temporary_path)
                _load_validated_index(
                    backup_temporary_path,
                    vector_store.embeddings,
                )
                os.replace(backup_temporary_path, backup_path)
                _sync_directory(index_path.parent)
            elif not preserve_previous:
                shutil.copyfile(temporary_path, backup_temporary_path)
                _sync_file(backup_temporary_path)
                _load_validated_index(
                    backup_temporary_path,
                    vector_store.embeddings,
                )
                os.replace(backup_temporary_path, backup_path)
                _sync_directory(index_path.parent)

            os.replace(temporary_path, index_path)
            _sync_directory(index_path.parent)
        finally:
            for path in (temporary_path, backup_temporary_path):
                if path.exists():
                    path.unlink()


def clear_study_index(index_path: Path) -> None:
    """Remove an index and its recovery copy after an explicit library clear."""
    with vector_index_lock(index_path):
        for path in (index_path, _backup_path(index_path)):
            if path.exists():
                path.unlink()
        _sync_directory(index_path.parent)


def chunk_study_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def study_index_path(session_id: str) -> Path:
    """Return the index path for a validated Streamlit session identifier."""
    if re.fullmatch(r"[a-f0-9]{32}", session_id) is None:
        raise ValueError("Invalid study-library session identifier.")
    return STUDY_LIBRARY_ROOT / session_id / "vector_store.json"


def load_study_vector_store(
    index_path: Path,
    task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    *,
    embeddings=None,
) -> InMemoryVectorStore | None:
    """Load an existing session index with the requested Gemini embedding task."""
    with vector_index_lock(index_path):
        selected_embeddings = embeddings or create_embeddings(task_type)
        if not index_path.is_file():
            if _backup_path(index_path).is_file():
                return _recover_index(index_path, selected_embeddings, None)
            return None
        try:
            return _load_validated_index(index_path, selected_embeddings)
        except VectorIndexCorruptionError as primary_error:
            return _recover_index(index_path, selected_embeddings, primary_error)


def index_chunks(
    chunks: list[Document],
    vector_store: InMemoryVectorStore,
    index_path: Path,
    progress_callback: Callable[[int, int], None] | None = None,
    deadline: float | None = None,
) -> int:
    """Add new chunks, persisting each rate-limited embedding batch."""
    with vector_index_lock(index_path):
        current_store = load_study_vector_store(
            index_path,
            "RETRIEVAL_DOCUMENT",
            embeddings=vector_store.embeddings,
        )
        if current_store is not None:
            vector_store.store.update(current_store.store)

        pending: list[tuple[str, Document]] = []
        chunk_numbers: dict[str, int] = {}

        for document in chunks:
            document_id = str(
                document.metadata.get(
                    "document_id", document.metadata.get("source", "unknown")
                )
            )
            chunk_number = chunk_numbers.get(document_id, 0)
            chunk_numbers[document_id] = chunk_number + 1
            chunk_id = hashlib.sha256(
                f"{document_id}\0{chunk_number}\0{document.page_content}".encode(
                    "utf-8"
                )
            ).hexdigest()
            if chunk_id not in vector_store.store:
                pending.append((chunk_id, document))

        if not pending:
            return 0

        index_path.parent.mkdir(parents=True, exist_ok=True)
        window_started_at = monotonic()
        items_in_window = 0
        indexed_count = 0
        for start in range(0, len(pending), EMBEDDING_BATCH_SIZE):
            if deadline is not None and monotonic() > deadline:
                raise TimeoutError("Document indexing exceeded its processing limit.")
            batch = pending[start : start + EMBEDDING_BATCH_SIZE]
            if items_in_window + len(batch) > RATE_LIMIT_REQUESTS_PER_MINUTE:
                wait_seconds = max(
                    0,
                    RATE_LIMIT_WINDOW_SECONDS - (monotonic() - window_started_at),
                )
                if wait_seconds:
                    sleep(wait_seconds)
                if deadline is not None and monotonic() > deadline:
                    raise TimeoutError(
                        "Document indexing exceeded its processing limit."
                    )
                window_started_at = monotonic()
                items_in_window = 0

            vector_store.add_documents(
                documents=[document for _, document in batch],
                ids=[chunk_id for chunk_id, _ in batch],
            )
            if deadline is not None and monotonic() > deadline:
                raise TimeoutError("Document indexing exceeded its processing limit.")
            items_in_window += len(batch)
            indexed_count += len(batch)
            save_vector_store(vector_store, index_path)
            if progress_callback:
                progress_callback(indexed_count, len(pending))

        return len(pending)


def remove_document_chunks(
    vector_store: InMemoryVectorStore,
    document_id: str,
    index_path: Path,
) -> int:
    """Remove every indexed chunk belonging to one uploaded document."""
    with vector_index_lock(index_path):
        current_store = load_study_vector_store(
            index_path,
            "RETRIEVAL_QUERY",
            embeddings=vector_store.embeddings,
        )
        if current_store is not None:
            vector_store.store = current_store.store
        chunk_ids = [
            chunk_id
            for chunk_id, item in vector_store.store.items()
            if item.get("metadata", {}).get("document_id") == document_id
        ]
        for chunk_id in chunk_ids:
            del vector_store.store[chunk_id]

        if chunk_ids:
            save_vector_store(
                vector_store,
                index_path,
                preserve_previous=False,
            )
        return len(chunk_ids)


def remove_study_document(index_path: Path, document_id: str) -> int:
    """Remove one document's chunks from a session index."""
    with vector_index_lock(index_path):
        vector_store = load_study_vector_store(index_path, "RETRIEVAL_QUERY")
        if vector_store is None:
            return 0
        return remove_document_chunks(vector_store, document_id, index_path)
