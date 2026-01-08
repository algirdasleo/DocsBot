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

        try:
            # Load system prompt from template
            system_prompt = prompt_manager.load_prompt("rag_chat.jinja")

            self._agent = create_agent(
                model=self.llm,
                tools=AGENT_TOOLS,
                system_prompt=system_prompt,
                checkpointer=InMemorySaver(),
            )
        except Exception as e:
            self._agent = None
            raise RuntimeError(f"Failed to initialize agent: {str(e)}") from e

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

        try:
            result = self._agent.invoke(
                {"messages": [{"role": "user", "content": user_input}]},
                {"configurable": {"thread_id": self.thread_id}},
            )

            if not result or "messages" not in result:
                return "I'm sorry, I couldn't generate a response. Please try again."

            self._message_history = result["messages"]

            return result["messages"][-1].content
        except Exception as e:
            return f"I encountered an error while processing your request: {str(e)}"

    def get_message_history(self) -> list[BaseMessage]:
        """Get the conversation history for current thread."""
        return self._message_history
