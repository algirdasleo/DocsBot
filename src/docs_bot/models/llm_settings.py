"""Settings for Chat LLM."""

from pydantic import BaseModel

from docs_bot.config.llm_providers import LLMProvider


class LLMSettings(BaseModel):
    """Settings for Chat LLM."""

    model_id: str = "gpt-4.1"
    provider: LLMProvider = LLMProvider.OPENAI
    temperature: float = 0.0


class RAGSettings(BaseModel):
    """Settings for Retrieval-Augmented Generation (RAG)."""

    chunk_size: int = 1500
    chunk_overlap: int = 200
