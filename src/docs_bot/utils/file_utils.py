"""Utility functions for file handling."""

import os
import tempfile
from contextlib import contextmanager

from streamlit.runtime.uploaded_file_manager import UploadedFile


@contextmanager
def save_uploaded_files(uploaded_files: list[UploadedFile]):
    """Context manager to save Streamlit uploaded files to a temporary directory and clean up after use."""
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    try:
        for uploaded_file in uploaded_files:
            path = os.path.join(temp_dir, uploaded_file.name)
            with open(path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(path)
        yield file_paths
    finally:
        for path in file_paths:
            try:
                os.remove(path)
            except Exception:
                pass
        try:
            os.rmdir(temp_dir)
        except Exception:
            pass
