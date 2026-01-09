"""Pipeline for Retrieval-Augmented Generation (RAG) tasks."""

import logging
import os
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


def extract_documents_from_path(
    file_path: str,
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
) -> list[Document]:
    """Extract documents from a file path using appropriate loaders."""
    file_name = os.path.basename(file_path)
    update_status(f"📁 Processing file: {file_name}", update_callback)

    name = file_name.lower()

    if name.endswith((".txt", ".md")):
        docs = TextLoader(file_path).load()
    elif name.endswith(".pdf"):
        docs = PyPDFLoader(file_path).load()
        if not _looks_clean(docs):
            docs = UnstructuredLoader(
                file_path=file_path,
                mode="elements",
            ).load()
    else:
        docs = UnstructuredLoader(
            file_path=file_path,
            mode="elements",
        ).load()

    return _add_document_metadata(docs, file_name, "file")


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
    file_paths: list[str],
    urls: list[str],
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
) -> list[Document]:
    """Extract documents from file paths and URLs."""
    docs: list[Document] = []
    for file_path in file_paths:
        file_docs = extract_documents_from_path(
            file_path=file_path, update_callback=update_callback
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
    file_paths: list[str] = [],
    urls: list[str] = [],
    update_callback: Callable[[str, Literal["running", "complete", "error"]], None]
    | None = None,
):
    """Ingest data into the knowledge base for RAG."""
    try:
        update_status("📥 Extracting documents...", update_callback)
        docs = extract_documents(
            file_paths=file_paths, urls=urls, update_callback=update_callback
        )

        update_status("⛓️ Filtering out already ingested documents...", update_callback)

        # Filter out already ingested documents before processing
        new_docs: list[tuple[Document, str]] = []
        seen_hashes = set()
        for doc in docs:
            doc_hash = compute_doc_hash(doc.page_content)
            if not hash_tracker.exists(doc_hash) and doc_hash not in seen_hashes:
                new_docs.append((doc, doc_hash))
                seen_hashes.add(doc_hash)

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


def querying(query: str) -> str:
    """Query the documentation and get an answer."""
    # Importing here due to circular import issue
    from docs_bot.agents.docs_agent import DocsAgent
    from docs_bot.config.llm_providers import LLMProvider
    from docs_bot.services.llm_factory import LLMFactory

    llm_factory = LLMFactory(
        provider=LLMProvider.OPENAI, model_id="gpt-4o-mini", temperature=0.0
    )
    agent = DocsAgent(llm=llm_factory.get_llm())

    return agent.get_response(query)
