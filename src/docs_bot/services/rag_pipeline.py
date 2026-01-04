"""Pipeline for Retrieval-Augmented Generation (RAG) tasks."""

import os
import tempfile
from collections.abc import Callable
from typing import Literal

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredURLLoader,
)
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from streamlit.runtime.uploaded_file_manager import UploadedFile

from docs_bot.config.settings import get_settings

settings = get_settings()


def _looks_clean(docs: list[Document]) -> bool:
    if not docs:
        return False

    sample = "".join(d.page_content for d in docs[:2])
    return (
        len(sample.strip()) > 500
        and "\x00" not in sample  # null bytes
        and "�" not in sample  # replacement characters
    )


def _add_document_metadata(
    docs: list[Document], source: str, source_type: str
) -> list[Document]:
    """Add source metadata to documents."""
    for doc in docs:
        doc.metadata["source"] = source
        doc.metadata["source_type"] = source_type
    return docs


def extract_documents_from_file(
    uploaded_file: UploadedFile,
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
) -> list[Document]:
    """Extract documents from an uploaded file using appropriate loaders."""
    update_status(f"📁 Processing file: {uploaded_file.name}", update_callback)

    name = uploaded_file.name.lower()

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=f"_{uploaded_file.name}"
    ) as tmp:
        tmp.write(uploaded_file.read())
        path = tmp.name

    try:
        if name.endswith((".txt", ".md")):
            docs = TextLoader(path).load()
        elif name.endswith(".pdf"):
            docs = PyPDFLoader(path).load()
            if not _looks_clean(docs):
                docs = UnstructuredLoader(
                    file_path=path,
                    mode="elements",
                ).load()
        else:
            docs = UnstructuredLoader(
                file_path=path,
                mode="elements",
            ).load()

        return _add_document_metadata(docs, uploaded_file.name, "file")
    finally:
        os.remove(path)


def extract_documents_from_url(
    url: str,
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
) -> list[Document]:
    """Extract documents from a URL using appropriate loaders."""
    update_status(f"🌐 Processing URL: {url}", update_callback)

    loader = UnstructuredURLLoader(
        urls=[url],
        mode="elements",
    )
    docs = loader.load()

    return _add_document_metadata(docs, url, "url")


def extract_documents(
    uploaded_files: list[UploadedFile],
    urls: list[str],
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
) -> list[Document]:
    """Extract documents from uploaded files and URLs."""
    docs: list[Document] = []
    for file in uploaded_files:
        docs.extend(
            extract_documents_from_file(
                uploaded_file=file, update_callback=update_callback
            )
        )

    for url in urls:
        docs.extend(
            extract_documents_from_url(url=url, update_callback=update_callback)
        )

    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Split documents into smaller chunks for better retrieval."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return text_splitter.split_documents(docs)


def update_status(
    message: str,
    callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
    status: Literal["running", "complete", "error"] = "running",
):
    """Update status via callback if provided."""
    if callback:
        callback(message, status)


def ingest_data(
    files: list[UploadedFile] = [],
    urls: list[str] = [],
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
):
    """Ingest data into the knowledge base for RAG."""
    try:
        update_status("📥 Extracting documents...", update_callback)
        docs = extract_documents(
            uploaded_files=files, urls=urls, update_callback=update_callback
        )

        update_status("✂️ Splitting documents...", update_callback)
        split_docs = split_documents(docs)

        update_status(
            "💾 Ingesting documents into the vector store...", update_callback
        )
        vector_store = PGVector(
            embeddings=OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY),
            connection=settings.DB_CONNECTION_STRING,
            collection_name="documents",
        )
        vector_store.add_documents(split_docs)

        update_status("✅ Ingestion complete!", update_callback, status="complete")
    except Exception as e:
        update_status(
            f"❌ Error during ingestion: {e}", update_callback, status="error"
        )
        raise e


def search_rag_documents(query: str, k: int = 5) -> list[Document]:
    """Search for relevant documents in the vector store."""
    vector_store = PGVector(
        embeddings=OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY),
        connection=settings.DB_CONNECTION_STRING,
        collection_name="documents",
    )
    return vector_store.similarity_search(query, k=k)


def clear_rag_data():
    """Clear all ingested RAG data from the database."""
    try:
        vector_store = PGVector(
            embeddings=OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY),
            connection=settings.DB_CONNECTION_STRING,
            collection_name="documents",
        )
        vector_store.delete_collection()
        return True
    except Exception as e:
        print(f"Error clearing RAG data: {e}")
        return False
