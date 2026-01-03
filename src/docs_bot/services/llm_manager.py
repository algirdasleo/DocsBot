"""OpenAI client service for interacting with the OpenAI API."""

from typing import Type

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseLanguageModel
from langchain_openai import ChatOpenAI
from langgraph.graph.message import BaseMessage
from pydantic import BaseModel

from docs_bot.config.llm_providers import LLMProvider
from docs_bot.config.settings import get_settings

settings = get_settings()


class LLMManager(BaseModel):
    """LLM Manager to handle different LLM clients."""

    def __init__(self, provider: LLMProvider, model: str, temperature=0.0):
        """Initialize LLMManager with API keys from settings."""
        self.openai_api_key = settings.OPENAI_API_KEY
        self.anthropic_api_key = (
            settings.ANTHROPIC_API_KEY if settings.ANTHROPIC_API_KEY else None
        )
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.llm = self._init_llm()

    def _init_llm(self) -> BaseLanguageModel:
        try:
            match self.provider:
                case LLMProvider.OPENAI:
                    return ChatOpenAI(
                        model=self.model,
                        temperature=self.temperature,
                        api_key=self.openai_api_key,
                    )
                case LLMProvider.ANTHROPIC:
                    if not self.anthropic_api_key:
                        raise ValueError("Anthropic API key is not set in settings.")

                    return ChatAnthropic(
                        model_name=self.model,
                        temperature=self.temperature,
                        api_key=self.anthropic_api_key,
                        timeout=60,
                        stop=None,
                    )
                case _:
                    raise ValueError(f"Unsupported LLM provider: {self.provider}")

        except Exception as ex:
            raise RuntimeError(
                f"Failed to initialize {self.provider.value} LLM client with model {self.model}: {str(ex)}"
            ) from ex

    def get_structured_response(
        self, messages: list[BaseMessage], output_model: Type[BaseModel]
    ):
        """Get structured response from LLM."""
        return self.llm.with_structured_output(output_model).invoke(messages)

    def get_response(self, messages: list[BaseMessage]) -> str:
        """Get response from LLM."""
        return self.llm.invoke(messages)

    def get_llm(self) -> BaseLanguageModel:
        """Get the underlying LLM instance."""
        return self.llm
