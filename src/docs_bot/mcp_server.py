"""MCP server for DocsBot."""

from fastmcp import FastMCP

from docs_bot.services.rag_pipeline import ingest_data, querying

mcp = FastMCP("DocsBot")


@mcp.tool()
def ingest_documents(
    file_paths: list[str] | None = None, urls: list[str] | None = None
) -> str:
    """Ingest documentation from files and URLs."""
    if not file_paths and not urls:
        return "No files or URLs provided."

    try:
        ingest_data(file_paths=file_paths or [], urls=urls or [])
        return "Successfully ingested data into the knowledge base."
    except Exception as e:
        return f"Error during ingestion: {str(e)}"


@mcp.tool()
def query_docs(query: str) -> str:
    """Ask a question based on the ingested technical documentation."""
    try:
        return querying(query)
    except Exception as e:
        return f"Error during query: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)
