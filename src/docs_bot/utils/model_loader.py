"""Model loader utility functions."""

import json
from pathlib import Path

import streamlit as st

from docs_bot.config.llm_providers import LLMProvider
from docs_bot.models.model_info import ModelInfo, ProviderModels


def load_models() -> None:
    """Load all available models into session state."""
    if st.session_state.get("provider_models"):
        return

    models_path = Path(__file__).parent.parent / "data" / "models.json"
    with open(models_path) as f:
        models_data: dict[str, list[dict]] = json.load(f)

    models = {}
    for provider_name, models_list in models_data.items():
        models[provider_name] = ProviderModels(
            provider=LLMProvider(provider_name),
            models=[ModelInfo(**model) for model in models_list],
        )

    st.session_state["provider_models"] = models


def load_provider_models(provider: LLMProvider) -> ProviderModels | None:
    """Load models for a specific provider."""
    load_models()
    return st.session_state["provider_models"].get(provider.value)
