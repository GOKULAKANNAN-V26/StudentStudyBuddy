from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore


def retrieve_study_sources(
    vector_store: InMemoryVectorStore,
    query: str,
    limit: int = 6,
) -> list[Document]:
    """Retrieve source passages from the active session's study library."""
    if not query.strip() or limit < 1:
        return []
    return vector_store.similarity_search(query, k=limit)