"""Configuration settings for environment-based secrets."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Pydantic BaseSettings class for environment-based configuration."""

    OPENAI_API_KEY: SecretStr  # Required due to Embedder usage
    ANTHROPIC_API_KEY: SecretStr | None = None

    class Config:
        """BaseSettings configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"


def get_settings() -> Settings:
    """Retrieve the settings instance."""
    return Settings()  # type: ignore
