"""Tools for the DocsAgent."""

from langchain.tools import tool
from tavily import TavilyClient

from docs_bot.config.llm_providers import LLMProvider
from docs_bot.config.settings import get_settings
from docs_bot.models.rewritten_queries import RewrittenQueries
from docs_bot.prompts.prompt_manager import prompt_manager
from docs_bot.services.llm_factory import LLMFactory
from docs_bot.services.rag_pipeline import search_rag_documents

settings = get_settings()

llm_factory = LLMFactory(
    provider=LLMProvider.OPENAI, model_id="gpt-4o-mini", temperature=0.7
)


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


@tool
def web_search(query: str) -> str:
    """Search the web for information using Tavily Search.

    Args:
        query: The search query to find information on the web.

    Returns:
        A formatted string containing web search results with URLs and summaries.
    """
    try:
        if not settings.TAVILY_API_KEY:
            return "Error: TAVILY_API_KEY not configured in settings. Inform the user to set it up."

        client = TavilyClient(api_key=settings.TAVILY_API_KEY.get_secret_value())
        response = client.search(query=query, max_results=3)

        results = response.get("results", [])
        if not results:
            return f"No web search results found for: '{query}'"

        formatted_results = []
        for i, res in enumerate(results, 1):
            title = res.get("title", "No Title")
            url = res.get("url", "No URL")
            content = res.get("content", "No content available.")
            formatted_results.append(f"**Web Result {i}** - {title}\n {url}\n{content}")

        return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error performing web search: {str(e)}"


@tool
def rewrite_query(query: str) -> str:
    """Rewrite and expand user query into 3 different formulations for broader retrieval coverage.

    Args:
        query: The original user query to rewrite.

    Returns:
        A formatted string containing 3 rewritten queries to cover different aspects of the user's intent.
    """
    try:
        llm = llm_factory.get_llm()

        system_prompt = prompt_manager.load_prompt(
            "query_rewrite.jinja", original_query=query
        )

        structured_llm = llm.with_structured_output(RewrittenQueries)
        result = structured_llm.invoke(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Generate the 3 rewritten queries now."},
            ]
        )

        if not isinstance(result, RewrittenQueries):
            return f"Result from Rewrite Query LLM was: {result}"

        formatted_output = f"""
            **Query Rewriting Results for:** "{query}"
            **Query 1:** {result.query_1}
            **Query 2:** {result.query_2}
            **Query 3:** {result.query_3}
        """

        return formatted_output
    except Exception as e:
        return f"Error rewriting query: {str(e)}"


# Export tools for agent
AGENT_TOOLS = [search_documents, web_search, rewrite_query]
