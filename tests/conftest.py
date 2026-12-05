"""Shared pytest fixtures."""

import pytest
import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    """Empty Streamlit's resource cache around every test.

    The app caches the embedding model, LLM and chain with ``st.cache_resource``. Without
    this, a fake object cached by one test would leak into the next test.
    """
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def fake_embeddings():
    """Offline embeddings: no model download needed."""
    return DeterministicFakeEmbedding(size=32)


@pytest.fixture
def sample_pages():
    """Two one-page Documents (diabetes, asthma) that look like pages loaded from a PDF."""
    return [
        Document(
            page_content="Diabetes mellitus is a condition in which blood sugar is too high. " * 20,
            metadata={"source": "data/raw/gale.pdf", "page": 0},
        ),
        Document(
            page_content="Asthma causes wheezing and shortness of breath. " * 20,
            metadata={"source": "data/raw/gale.pdf", "page": 1},
        ),
    ]
