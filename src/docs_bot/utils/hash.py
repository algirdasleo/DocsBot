"""Hash tracker for managing ingested document hashes."""

import hashlib
from uuid import UUID

import psycopg2
import streamlit as st

from docs_bot.config.settings import get_settings

settings = get_settings()


class HashTracker:
    """Tracks ingested document hashes to avoid duplicates."""

    def __init__(self, connection_string: str):
        """Load existing hashes from database."""
        self.hashes = set()
        conn = psycopg2.connect(connection_string)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT doc_hash FROM document_hashes")
            self.hashes = {row[0] for row in cursor.fetchall()}
            cursor.close()
        finally:
            conn.close()

    def exists(self, doc_hash: str) -> bool:
        """Check if a document hash already exists."""
        return doc_hash in self.hashes

    def add(
        self,
        doc_hash: str,
        doc_uuid: UUID | None = None,
        collection_name: str = "documents",
    ) -> None:
        """Add a new document hash to the tracker and database."""
        self.hashes.add(doc_hash)

        # If doc_uuid is provided, persist to database
        if doc_uuid:
            conn = psycopg2.connect(settings.DB_CONNECTION_STRING)
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO document_hashes (doc_hash, doc_uuid, collection_name) VALUES (%s, %s, %s)",
                    (doc_hash, doc_uuid, collection_name),
                )
                conn.commit()
                cursor.close()
            finally:
                conn.close()


@st.cache_resource
def get_hash_tracker() -> HashTracker:
    """Get or create cached HashTracker instance."""
    return HashTracker(settings.DB_CONNECTION_STRING)


def compute_doc_hash(content: str) -> str:
    """Generate SHA-256 hash for full document content."""
    return hashlib.sha256(content.encode()).hexdigest()
