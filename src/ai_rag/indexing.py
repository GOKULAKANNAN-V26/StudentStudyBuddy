from typing import Literal

from langchain_google_genai import GoogleGenerativeAIEmbeddings

EMBEDDING_BATCH_SIZE = 75
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_REQUESTS_PER_MINUTE = 100


def create_embeddings(
    task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type=task_type,
    )
