"""Model for rewritten queries."""

from pydantic import BaseModel


class RewrittenQueries(BaseModel):
    """Structured output for rewritten queries."""

    query_1: str
    query_2: str
    query_3: str
