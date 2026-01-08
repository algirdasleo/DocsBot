"""Docs Agent for RAG-based conversations."""

from typing import Type

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, PrivateAttr

from docs_bot.agents.tools import AGENT_TOOLS
from docs_bot.prompts.prompt_manager import prompt_manager
from docs_bot.utils.agent_utils import get_initial_messages


class DocsAgent(BaseModel):
    """Agent for handling document-related tasks."""

    llm: BaseChatModel
    thread_id: str = "default_thread"
    _message_history: list[BaseMessage] = PrivateAttr(default_factory=list)
    _agent = PrivateAttr()

    def model_post_init(self, __context) -> None:
        """Initialize the agent after model creation."""
        self._message_history = get_initial_messages()

        # Load system prompt from template
        system_prompt = prompt_manager.load_prompt("rag_chat.jinja")

        self._agent = create_agent(
            model=self.llm,
            tools=AGENT_TOOLS,
            system_prompt=system_prompt,
            checkpointer=InMemorySaver(),
        )

    def get_structured_response(
        self, messages: list[BaseMessage], output_model: Type[BaseModel]
    ):
        """Get structured response from LLM."""
        if not self.llm:
            raise ValueError("LLM is not initialized.")
        return self.llm.with_structured_output(output_model).invoke(messages)

    def get_response(self, user_input: str) -> str:
        """Get response from LLM with automatic message tracking."""
        if not self._agent:
            raise ValueError("Agent is not initialized.")

        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            {"configurable": {"thread_id": self.thread_id}},
        )

        # Update local history with all messages from result
        self._message_history = result["messages"]

        # Return the last message content
        return result["messages"][-1].content

    def get_message_history(self) -> list[BaseMessage]:
        """Get the conversation history for current thread."""
        return self._message_history
