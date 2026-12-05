"""LLM factory."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from medical_chatbot.config import settings


def get_llm() -> BaseChatModel:
    """Create the Gemini chat model.

    Returns:
        A LangChain chat model configured from ``settings`` (model name, temperature, API key).

    Raises:
        RuntimeError: If ``GOOGLE_API_KEY`` is not set.
    """
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model_name,
        temperature=settings.llm_temperature,
        google_api_key=settings.google_api_key,
    )
