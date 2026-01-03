"""Main entry point for the DocsBot Streamlit application."""

from pathlib import Path

import streamlit as st

st.set_page_config(layout="wide")

pages = [
    st.Page(Path("pages/data.py"), title="📊 Data Ingestion"),
    st.Page(Path("pages/chat.py"), title="💬 Documents Chat"),
    st.Page(Path("pages/settings.py"), title="⚙️ Settings"),
]

nav = st.navigation(pages, position="top")

nav.run()
