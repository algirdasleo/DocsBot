"""Tools for the DocsAgent."""

from langchain.tools import tool

from docs_bot.services.rag_pipeline import search_rag_documents


@tool
def search_documents(query: str) -> str:
    """Search the RAG database for relevant documents based on a query.

    Args:
        query: The search query to find relevant documents.

    Returns:
        A formatted string containing the search results with document content and source citations.
    """
    try:
        results = search_rag_documents(query=query, k=5)
        if not results:
            return "No documents found matching the query."

        formatted_results = []
        for i, doc in enumerate(results, 1):
            content_preview = doc.page_content[:300]
            source = doc.metadata.get("source", "Unknown source")
            source_type = doc.metadata.get("source_type", "unknown")

            # Format based on source type
            if source_type == "url":
                source_info = f"🔗 {source}"
            else:
                source_info = f"📄 {source}"

            formatted_results.append(
                f"**Result {i}** - {source_info}\n{content_preview}..."
            )

        return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error searching documents: {str(e)}"


# Export tools for agent
AGENT_TOOLS = [search_documents]
