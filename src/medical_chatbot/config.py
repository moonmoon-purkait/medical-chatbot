"""Central configuration. Every setting lives here, so no other module hardcodes paths or names."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """All tunable settings, read once at start-up (environment variables override defaults)."""

    # Paths
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    vectorstore_dir: Path = PROJECT_ROOT / "vectorstore" / "db_faiss"

    # Ingestion
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Retrieval
    retriever_top_k: int = int(os.getenv("RETRIEVER_TOP_K", "3"))
    upload_top_k: int = int(os.getenv("UPLOAD_TOP_K", "5"))

    # Uploaded PDFs (the maximum file SIZE is set in .streamlit/config.toml)
    max_upload_pages: int = int(os.getenv("MAX_UPLOAD_PAGES", "300"))

    # LLM (Google Gemini via AI Studio free tier)
    llm_model_name: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    llm_temperature: float = 0.0

    @property
    def google_api_key(self) -> str | None:
        """Return the Gemini API key from the environment, or ``None`` if it is not set."""
        return os.getenv("GOOGLE_API_KEY")


settings = Settings()
