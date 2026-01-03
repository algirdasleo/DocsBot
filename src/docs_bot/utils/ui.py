"""Utility functions for Streamlit UI components."""

from typing import Literal

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages import BaseMessage


def display_message(message: BaseMessage, icon: str | None = None):
    """Display a single chat message."""
    role_map: dict[str, Literal["user", "assistant", "system"]] = {
        "human": "user",
        "ai": "assistant",
        "system": "system",
    }

    with st.chat_message(name=role_map.get(message.type, "user"), avatar=icon):
        st.write(message.content)


def display_messages():
    """Display all chat messages from session state."""
    messages: list[BaseMessage] = st.session_state.get("chat_messages", [])

    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue

        if isinstance(msg, (HumanMessage, AIMessage)):
            display_message(message=msg)


def update_messages(
    new_message: BaseMessage,
) -> list[BaseMessage]:
    """Update chat messages in session state and display the new message."""
    messages: list[BaseMessage] = st.session_state.get("chat_messages", [])
    messages.append(new_message)
    st.session_state.chat_messages = messages
    display_message(message=new_message)

    return messages
