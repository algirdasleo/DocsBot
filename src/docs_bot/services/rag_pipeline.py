"""Pipeline for Retrieval-Augmented Generation (RAG) tasks."""

import logging
import os
import tempfile
from collections.abc import Callable
from typing import Literal
from uuid import uuid4

import psycopg2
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
from docs_bot.utils.hash import compute_doc_hash, get_hash_tracker

logger = logging.getLogger(__name__)
settings = get_settings()

hash_tracker = get_hash_tracker()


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
        file_docs = extract_documents_from_file(
            uploaded_file=file, update_callback=update_callback
        )
        file_docs = [d for d in file_docs if d.page_content.strip()]
        docs.extend(file_docs)

    for url in urls:
        url_docs = extract_documents_from_url(url=url, update_callback=update_callback)
        url_docs = [d for d in url_docs if d.page_content.strip()]
        docs.extend(url_docs)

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

        update_status("⛓️ Filtering out already ingested documents...", update_callback)

        # Filter out already ingested documents before processing
        new_docs: list[tuple[Document, str]] = []
        for doc in docs:
            doc_hash = compute_doc_hash(doc.page_content)
            if not hash_tracker.exists(doc_hash):
                new_docs.append((doc, doc_hash))

        if not new_docs:
            update_status(
                "✅ No new documents to ingest", update_callback, status="complete"
            )
            return

        docs = new_docs

        vector_store = PGVector(
            embeddings=OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY),
            connection=settings.DB_CONNECTION_STRING,
            collection_name="documents",
            use_jsonb=True,
        )

        conn = psycopg2.connect(settings.DB_CONNECTION_STRING)
        cursor = conn.cursor()

        update_status("🛠️ Splitting and ingesting documents...", update_callback)

        try:
            for doc, doc_hash in docs:
                doc_uuid = uuid4()

                chunks = split_documents([doc])

                if not chunks:
                    continue
                # Create unique IDs for each chunk using doc_uuid and chunk index
                # Set the ID in the document metadata
                for i, chunk in enumerate(chunks):
                    chunk.metadata["id"] = f"{doc_uuid}-{i}"

                chunk_ids = [f"{doc_uuid}-{i}" for i in range(len(chunks))]

                try:
                    vector_store.add_documents(chunks, ids=chunk_ids)
                except Exception as e:
                    logger.error(f"Error adding documents: {e}", exc_info=True)
                    raise

                # Insert document hash into document_hashes table
                hash_tracker.add(
                    doc_hash, doc_uuid=doc_uuid, collection_name="documents"
                )

            conn.commit()
        finally:
            cursor.close()
            conn.close()

        update_status("✅ Ingestion complete!", update_callback, status="complete")
    except Exception as e:
        update_status(
            f"❌ Error during ingestion: {e}", update_callback, status="error"
        )
        raise e


def search_rag_documents(query: str, k: int = 5) -> list[Document]:
    """Search for relevant documents in the vector store."""
    try:
        vector_store = PGVector(
            embeddings=OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY),
            connection=settings.DB_CONNECTION_STRING,
            collection_name="documents",
        )
        return vector_store.similarity_search(query, k=k)
    except Exception as e:
        logger.error(f"RAG search failed: {e}")
        return []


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
