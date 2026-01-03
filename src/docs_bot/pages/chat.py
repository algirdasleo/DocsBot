"""Technical Documentation Chat Page."""

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, SystemMessage

from docs_bot.models.llm_settings import LLMSettings
from docs_bot.services.llm_manager import LLMManager
from docs_bot.utils.ui import display_message, display_messages, update_messages

display_message(
    SystemMessage(
        """Welcome to the :blue-background[💬 Technical Documentation Chat!] 
        If you would like to add more data, navigate to the :violet-background[📊 Data Ingestion] page."""
    ),
    icon="⚡️",
)

chat_messages = st.session_state.get("chat_messages", [])
system_prompt = st.session_state.get("system_prompt")

display_messages()

# Continue conversation
if prompt := st.chat_input():
    update_messages(HumanMessage(content=prompt))
    llm_settings = st.session_state.get("llm_settings", LLMSettings())
    llm_manager = LLMManager(
        provider=llm_settings.provider,
        model_id=llm_settings.model_id,
        temperature=llm_settings.temperature,
    )
    response = llm_manager.get_response(
        messages=st.session_state.get("chat_messages", []),
    )
    update_messages(new_message=AIMessage(content=str(response)))
