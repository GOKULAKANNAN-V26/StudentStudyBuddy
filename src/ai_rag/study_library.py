import hashlib
import re
from pathlib import Path
from time import monotonic, sleep
from typing import Callable, Literal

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

STUDY_LIBRARY_ROOT = PROJECT_ROOT / ".ai_rag" / "study_sessions"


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
) -> InMemoryVectorStore | None:
    """Load an existing session index with the requested Gemini embedding task."""
    if not index_path.is_file():
        return None
    return InMemoryVectorStore.load(
        str(index_path),
        create_embeddings(task_type),
    )


def index_chunks(
    chunks: list[Document],
    vector_store: InMemoryVectorStore,
    index_path: Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> int:
    """Add new chunks, persisting each rate-limited embedding batch."""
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
            f"{document_id}\0{chunk_number}\0{document.page_content}".encode("utf-8")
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
        batch = pending[start : start + EMBEDDING_BATCH_SIZE]
        if items_in_window + len(batch) > RATE_LIMIT_REQUESTS_PER_MINUTE:
            wait_seconds = max(
                0,
                RATE_LIMIT_WINDOW_SECONDS - (monotonic() - window_started_at),
            )
            if wait_seconds:
                sleep(wait_seconds)
            window_started_at = monotonic()
            items_in_window = 0

        vector_store.add_documents(
            documents=[document for _, document in batch],
            ids=[chunk_id for chunk_id, _ in batch],
        )
        items_in_window += len(batch)
        indexed_count += len(batch)
        vector_store.dump(str(index_path))
        if progress_callback:
            progress_callback(indexed_count, len(pending))

    return len(pending)


def remove_document_chunks(
    vector_store: InMemoryVectorStore,
    document_id: str,
    index_path: Path,
) -> int:
    """Remove every indexed chunk belonging to one uploaded document."""
    chunk_ids = [
        chunk_id
        for chunk_id, item in vector_store.store.items()
        if item.get("metadata", {}).get("document_id") == document_id
    ]
    for chunk_id in chunk_ids:
        del vector_store.store[chunk_id]

    if chunk_ids:
        if vector_store.store:
            vector_store.dump(str(index_path))
        elif index_path.is_file():
            index_path.unlink()
    return len(chunk_ids)


def remove_study_document(index_path: Path, document_id: str) -> int:
    """Remove one document's chunks from a session index."""
    vector_store = load_study_vector_store(index_path, "RETRIEVAL_QUERY")
    if vector_store is None:
        return 0
    return remove_document_chunks(vector_store, document_id, index_path)
