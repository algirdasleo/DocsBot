"""Settings page for LLM and RAG configurations."""

import streamlit as st

from docs_bot.config.llm_providers import LLMProvider
from docs_bot.models.llm_settings import LLMSettings
from docs_bot.models.rag_settings import RAGSettings
from docs_bot.services.model_loader import load_provider_models

st.subheader("⚙️ LLM Settings")

with st.expander(expanded=True, label="LLM Settings"):
    provider = st.selectbox(
        label="**LLM Provider**",
        options=list(LLMProvider),
        format_func=lambda x: x.value.title(),
    )

    models = load_provider_models(provider)
    model = st.selectbox(label="**Model**", options=models, index=0)

    temperature = st.slider(
        label="**:red-background[Temperature]** - Controls randomness (0 - deterministic, 1 - creative)",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
    )

    st.session_state.llm_settings = LLMSettings(
        provider=provider, model=model, temperature=temperature
    )

st.subheader("⚙️ RAG Settings")

with st.expander(expanded=True, label="RAG Settings"):
    st.button(
        "Delete Ingested Data",
        type="primary",
        help="Wipe all RAG data from the database",
    )

    chunk_size = st.number_input(
        label="**:red-background[Chunk Size]** - Number of characters per chunk",
        min_value=100,
        max_value=5000,
        value=1500,
        step=100,
    )

    chunk_overlap = st.number_input(
        label="**:red-background[Chunk Overlap]** - Number of overlapping characters between chunks",
        min_value=0,
        max_value=500,
        value=200,
        step=50,
    )

    st.session_state.rag_settings = RAGSettings(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
