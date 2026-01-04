"""OpenAI client service for interacting with the OpenAI API."""

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from docs_bot.config.llm_providers import LLMProvider
from docs_bot.config.settings import get_settings

settings = get_settings()


class LLMFactory(BaseModel):
    """Factory for creating LLM instances."""

    provider: LLMProvider
    model_id: str
    temperature: float = 0.0
    llm: BaseChatModel | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    def model_post_init(self, __context):
        """Initialize the LLM after loading API keys from settings."""
        self.openai_api_key = settings.OPENAI_API_KEY
        self.anthropic_api_key = (
            settings.ANTHROPIC_API_KEY if settings.ANTHROPIC_API_KEY else None
        )
        self.llm = self._init_llm()

    def _init_llm(self) -> BaseChatModel:
        try:
            match self.provider:
                case LLMProvider.OPENAI:
                    return ChatOpenAI(
                        model=self.model_id,
                        temperature=self.temperature,
                        api_key=self.openai_api_key,
                    )
                case LLMProvider.ANTHROPIC:
                    if not self.anthropic_api_key:
                        raise ValueError("Anthropic API key is not set in settings.")

                    return ChatAnthropic(
                        model_name=self.model_id,
                        temperature=self.temperature,
                        api_key=self.anthropic_api_key,
                        timeout=None,
                        stop=None,
                    )
                case _:
                    raise ValueError(f"Unsupported LLM provider: {self.provider}")

        except Exception as ex:
            raise RuntimeError(
                f"Failed to initialize {self.provider.value} LLM client with model {self.model_id}: {str(ex)}"
            ) from ex

    def get_llm(self) -> BaseChatModel:
        """Get the underlying LLM instance."""
        if not self.llm:
            raise ValueError("LLM is not initialized.")
        return self.llm
