"""Settings for Retrieval-Augmented Generation (RAG)."""

from pydantic import BaseModel


class RAGSettings(BaseModel):
    """Settings for Retrieval-Augmented Generation (RAG)."""

    chunk_size: int = 2000
    chunk_overlap: int = 500
