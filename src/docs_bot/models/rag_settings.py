"""Settings for Retrieval-Augmented Generation (RAG)."""

from pydantic import BaseModel


class RAGSettings(BaseModel):
    """Settings for Retrieval-Augmented Generation (RAG)."""

    chunk_size: int = 3000
    chunk_overlap: int = 500
