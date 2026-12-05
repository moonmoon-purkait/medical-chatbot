"""Embedding model factory. Ingestion and chat MUST use the same model, so both call this."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from medical_chatbot.config import settings


def get_embeddings() -> Embeddings:
    """Create the embedding model named in ``settings.embedding_model_name``.

    Loading the model is slow (the first run also downloads it), so callers that run often,
    such as the Streamlit app, should create it once and reuse it.

    Returns:
        A LangChain ``Embeddings`` object that turns text into vectors.
    """
    # Imported lazily: loading sentence-transformers (torch) is slow, so only pay for it when used.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
