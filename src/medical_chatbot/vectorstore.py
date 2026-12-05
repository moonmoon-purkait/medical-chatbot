"""Build, save and load the FAISS vector store."""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from medical_chatbot.config import settings


def build_vectorstore(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """Embed the chunks and create a new in-memory FAISS index.

    Args:
        chunks: The text chunks to index.
        embeddings: The embedding model used to turn each chunk into a vector.

    Returns:
        A FAISS vector store. It lives in memory until you call :func:`save_vectorstore`.
    """
    return FAISS.from_documents(chunks, embeddings)


def save_vectorstore(db: FAISS, path: Path | None = None) -> Path:
    """Save a FAISS index to disk.

    Args:
        db: The index to save.
        path: Target folder. Defaults to ``settings.vectorstore_dir``.

    Returns:
        The folder the index was written to.
    """
    path = path or settings.vectorstore_dir
    path.parent.mkdir(parents=True, exist_ok=True)
    db.save_local(str(path))
    return path


def load_vectorstore(embeddings: Embeddings, path: Path | None = None) -> FAISS:
    """Load a saved index. Raises FileNotFoundError with a helpful message if it was never built.

    Args:
        embeddings: The embedding model. It must be the same one used to build the index.
        path: Folder containing the saved index. Defaults to ``settings.vectorstore_dir``.

    Returns:
        The loaded FAISS vector store.

    Raises:
        FileNotFoundError: If no index exists at ``path``.
    """
    path = path or settings.vectorstore_dir
    if not (path / "index.faiss").exists():
        raise FileNotFoundError(
            f"No vector store found at '{path}'. Add PDFs to '{settings.raw_data_dir}' "
            "and run:  uv run medibot-ingest"
        )
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
