"""Model information and configuration schemas."""

from pydantic import BaseModel

from docs_bot.config.llm_providers import LLMProvider


class ModelInfo(BaseModel):
    """Information about a specific LLM model."""

    name: str
    id: str


class ProviderModels(BaseModel):
    """Models available for a specific LLM provider."""

    provider: LLMProvider
    models: list[ModelInfo]
