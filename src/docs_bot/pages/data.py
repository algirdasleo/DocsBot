"""Data Ingestion Page."""

from typing import Literal

import streamlit as st

from docs_bot.services.rag_pipeline import ingest_data
from docs_bot.utils.file_utils import save_uploaded_files

st.header("📊 Technical Documentation Data Ingestion")
st.markdown(
    "Upload your documentation files, URLs to enhance the knowledge base for technical documentation chat."
)

with st.expander("Upload Files", expanded=True):
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        accept_multiple_files=True,
        type=["pdf", "docx", "txt"],
    )

with st.expander("Website URLs", expanded=True):
    uploaded_urls = st.text_area(
        "Enter website URLs (one per line)",
        placeholder="https://example.com/docs\nhttps://another-example.com/guide",
        height=150,
    )

if st.button("Ingest Data", type="primary"):
    if not uploaded_files and not uploaded_urls.strip():
        st.warning("Please upload files or enter URLs to ingest data.")
        st.stop()

    with st.status("Ingesting data ...") as status_bar:

        def update_status(
            message: str, status: Literal["running", "complete", "error"]
        ):
            """Update status message in Streamlit."""
            status_bar.update(label=message, state=status)
            st.write(message)

        with save_uploaded_files(uploaded_files) as file_paths:
            try:
                ingest_data(
                    file_paths=file_paths,
                    urls=[
                        url.strip() for url in uploaded_urls.splitlines() if url.strip()
                    ],
                    update_callback=update_status,
                )
            except Exception as e:
                st.error(f"Ingestion failed: {e}")
