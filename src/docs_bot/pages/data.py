"""Data Ingestion Page."""

import streamlit as st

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

    if uploaded_files:
        st.info(f"Ingesting {len(uploaded_files)} files...")
    if uploaded_urls.strip():
        url_list = [url.strip() for url in uploaded_urls.splitlines() if url.strip()]
        st.info(f"Ingesting {len(url_list)} URL(s)...")
