"""Agent-related utility functions."""

from langchain_core.messages import AIMessage, BaseMessage


def get_initial_messages() -> list[BaseMessage]:
    """Get the initial greeting message for the agent."""
    return [
        AIMessage(
            content="Hello! I'm your Technical Documentation Assistant. "
            "I can help you search through your uploaded documents, "
            "answer questions about them, or even search the web for external info. "
            "How can I assist you today?"
        )
    ]
