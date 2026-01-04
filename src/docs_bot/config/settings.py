"""Configuration settings for environment-based secrets."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Pydantic BaseSettings class for environment-based configuration."""

    OPENAI_API_KEY: SecretStr  # Required due to Embedder usage
    ANTHROPIC_API_KEY: SecretStr | None = None
    POSTGRES_USER: str
    POSTGRES_PASSWORD: SecretStr
    POSTGRES_DB: str = "docs_bot"
    DB_CONNECTION_STRING: str | None = None

    def __init__(self, **data):
        """Initialize settings and construct DB_CONNECTION_STRING if not provided."""
        super().__init__(**data)
        if not self.DB_CONNECTION_STRING:
            self.DB_CONNECTION_STRING = (
                f"postgresql://{self.POSTGRES_USER}:"
                f"{self.POSTGRES_PASSWORD.get_secret_value()}@db:5432/"
                f"{self.POSTGRES_DB}"
            )

    class Config:
        """BaseSettings configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"


def get_settings() -> Settings:
    """Retrieve the settings instance."""
    return Settings()  # type: ignore
