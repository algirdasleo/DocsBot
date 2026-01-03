"""Technical Documentation Chat Page."""

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, SystemMessage

from docs_bot.utils.ui import display_message, update_messages

display_message(
    SystemMessage(
        """Welcome to the :blue-background[💬 Technical Documentation Chat!] 
        If you would like to add more data, navigate to the :violet-background[📊 Data Ingestion] page."""
    ),
    icon="⚡️",
)

chat_messages = st.session_state.get("chat_messages", [])
system_prompt = st.session_state.get("system_prompt")

# Continue conversation
if prompt := st.chat_input():
    update_messages(HumanMessage(content=prompt))
    response = get_openai_response(
        messages=st.session_state.get("chat_messages", []),
    )
    update_messages(new_message=AIMessage(content=str(response)))
