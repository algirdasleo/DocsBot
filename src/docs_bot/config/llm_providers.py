"""LLM Provider configurations."""

from enum import StrEnum


class LLMProvider(StrEnum):
    """Enumeration of supported LLM providers."""

    OPENAI = "OpenAI"
    ANTHROPIC = "Anthropic"
