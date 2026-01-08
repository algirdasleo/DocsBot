"""Technical Documentation Chat Page."""

import streamlit as st

from docs_bot.agents.docs_agent import DocsAgent
from docs_bot.models.llm_settings import LLMSettings
from docs_bot.services.llm_factory import LLMFactory

# Initialize agent in session state
if "docs_agent" not in st.session_state:
    try:
        llm_settings = st.session_state.get("llm_settings", LLMSettings())
        llm_factory = LLMFactory(
            provider=llm_settings.provider,
            model_id=llm_settings.model_id,
            temperature=llm_settings.temperature,
        )
        st.session_state.docs_agent = DocsAgent(llm=llm_factory.get_llm())
    except Exception as e:
        st.error(f"Failed to initialize DocsAgent: {str(e)}")
        st.info("Check your settings or API keys.")
        st.stop()

# Display chat history
agent = st.session_state.docs_agent
for message in agent.get_message_history():
    if message.type in ["human", "ai"]:
        with st.chat_message(message.type):
            st.write(message.content)

# Handle user input
if prompt := st.chat_input():
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = agent.get_response(prompt)
            st.write(response)
