"""Settings page for LLM and RAG configurations."""

import streamlit as st

from docs_bot.config.llm_providers import LLMProvider
from docs_bot.models.llm_settings import LLMSettings
from docs_bot.models.rag_settings import RAGSettings
from docs_bot.services.rag_pipeline import clear_rag_data
from docs_bot.utils.model_loader import load_provider_models

st.subheader("⚙️ LLM Settings")

with st.expander(expanded=True, label="LLM Settings"):
    provider = st.selectbox(
        label="**LLM Provider**",
        options=list(LLMProvider),
        format_func=lambda x: x.value.title(),
    )

    provider_models = load_provider_models(provider)
    if not provider_models:
        st.warning(
            f"No models found for provider :red[{provider.value}]. Please check the configuration."
        )
        st.stop()

    model = st.selectbox(
        label="**Model**",
        options=provider_models.models,
        format_func=lambda x: x.name,
        index=0,
    )

    temperature = st.slider(
        label="**:red-background[Temperature]** - Controls randomness (0 - deterministic, 1 - creative)",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
    )

    st.session_state.llm_settings = LLMSettings(
        provider=provider, model_id=model.id, temperature=temperature
    )

st.subheader("⚙️ RAG Settings")

with st.expander(expanded=True, label="RAG Settings"):
    if st.button(
        "Delete Ingested Data",
        type="primary",
        help="Wipe all RAG data from the database",
    ):
        with st.spinner("Clearing data..."):
            success = clear_rag_data()
            if success:
                st.success("✅ RAG data cleared successfully!")
            else:
                st.error("❌ Failed to clear RAG data. Check logs for details.")

    chunk_size = st.number_input(
        label="**:red-background[Chunk Size]** - Number of characters per chunk",
        min_value=100,
        max_value=5000,
        value=2000,
        step=100,
    )

    chunk_overlap = st.number_input(
        label="**:red-background[Chunk Overlap]** - Number of overlapping characters between chunks",
        min_value=0,
        max_value=1000,
        value=500,
        step=50,
    )

    st.session_state.rag_settings = RAGSettings(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
