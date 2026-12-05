"""Streamlit frontend.

Run:  uv run streamlit run src/medical_chatbot/app.py

The sidebar offers two modes:

* Medical knowledge base**: answers from the FAISS index built by ``medibot-ingest``.
* My uploaded PDF**: answers from a PDF the user uploads. Its index is built in memory.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import streamlit as st
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable

from medical_chatbot.config import settings
from medical_chatbot.embeddings import get_embeddings
from medical_chatbot.ingestion import UploadError, build_upload_vectorstore
from medical_chatbot.llm import get_llm
from medical_chatbot.rag import Source, ask, build_rag_chain
from medical_chatbot.vectorstore import load_vectorstore

DISCLAIMER = (
    "This chatbot answers only from the documents already loaded. "
    "It is for information, not medical advice. Please consult a doctor for health decisions."
)
UPLOAD_NOTICE = (
    "Your PDF is kept in memory for this session only and is never saved to disk. "
    "The passages relevant to each question are sent to Google Gemini. On the free tier, "
    "Google may use prompts to improve its products (check the current terms), so avoid "
    "uploading documents you are not comfortable sharing."
)

MODE_KNOWLEDGE_BASE = "Medical knowledge base"
MODE_UPLOAD = "My uploaded PDF"


@dataclass
class UploadSession:
    """The result of processing one uploaded PDF, kept in ``st.session_state`` (per visitor).

    Attributes:
        key: Identity of the file (name + content hash), used to avoid re-indexing it.
        chain: The RAG chain over the PDF, or ``None`` if the PDF could not be used.
        error: A user-friendly reason the PDF could not be used, or ``None`` on success.
    """

    key: str
    chain: Runnable[dict[str, Any], Any] | None = None
    error: str | None = None


@st.cache_resource(show_spinner="Loading embedding model...")
def get_shared_embeddings() -> Embeddings:
    """Load the embedding model once and share it between all visitors and reruns.

    Safe to share: it holds no user data.

    Returns:
        The embedding model used for both the knowledge base and uploaded PDFs.
    """
    return get_embeddings()


@st.cache_resource
def get_shared_llm() -> BaseChatModel:
    """Create the Gemini client once and share it. Safe to share: it holds no user data.

    Returns:
        The chat model.

    Raises:
        RuntimeError: If ``GOOGLE_API_KEY`` is not set.
    """
    return get_llm()


@st.cache_resource(show_spinner="Loading knowledge base...")
def get_knowledge_base_chain() -> Runnable[dict[str, Any], Any]:
    """Build the knowledge-base chain once and reuse it across reruns and visitors.

    Safe to share: the knowledge base is the same for everyone.

    Returns:
        The RAG chain over the saved FAISS index.

    Raises:
        RuntimeError: If ``GOOGLE_API_KEY`` is not set.
        FileNotFoundError: If the index was never built (run ``medibot-ingest``).
    """
    # The LLM is created first so a missing API key fails fast, before any model loading.
    llm = get_shared_llm()
    return build_rag_chain(llm, load_vectorstore(get_shared_embeddings()))


def file_key(file_name: str, data: bytes) -> str:
    """Make an identity string for an uploaded file.

    Streamlit reruns the whole script on every click, so this is how the app recognises
    that it already processed the same file.

    Args:
        file_name: Name of the uploaded file.
        data: The raw bytes of the file.

    Returns:
        A string combining the name and a SHA-256 hash of the content.
    """
    return f"{file_name}:{hashlib.sha256(data).hexdigest()}"


def get_upload_chain(uploaded_file: Any) -> Runnable[dict[str, Any], Any] | None:
    """Return the chain for the uploaded PDF, indexing it only if it is a new file.

    The index is stored in ``st.session_state`` (private to this visitor), never in a
    shared cache and never on disk. Failures are remembered too, so a bad file is not
    re-read on every rerun.

    Args:
        uploaded_file: The object returned by ``st.file_uploader`` (not ``None``).

    Returns:
        The RAG chain over the PDF, or ``None`` if the PDF cannot be used (the reason is
        shown to the user with ``st.error``).

    Raises:
        RuntimeError: If ``GOOGLE_API_KEY`` is not set.
    """
    data = uploaded_file.getvalue()
    key = file_key(uploaded_file.name, data)

    session: UploadSession | None = st.session_state.get("upload")
    if session is None or session.key != key:
        llm = get_shared_llm()  # fail fast on a missing key, before the slow embedding step
        with st.spinner(f"Reading and indexing '{uploaded_file.name}'..."):
            try:
                db = build_upload_vectorstore(uploaded_file.name, data, get_shared_embeddings())
                session = UploadSession(
                    key, chain=build_rag_chain(llm, db, top_k=settings.upload_top_k)
                )
            except UploadError as exc:
                session = UploadSession(key, error=str(exc))
        st.session_state.upload = session

    if session.error:
        st.error(session.error)
    return session.chain


def render_sources(sources: list[Source]) -> None:
    """Show the passages an answer was based on, inside a collapsible panel.

    Args:
        sources: The passages returned with the answer.
    """
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            page = f", page {src.page}" if src.page else ""
            st.markdown(f"**{i}. {src.file_name}{page}**")
            st.caption(src.snippet)


def reset_chat_if_source_changed(source_id: str) -> None:
    """Clear the chat history when the document being searched changes.

    Without this, answers about the old document would stay on screen next to questions
    about the new one.

    Args:
        source_id: Identifies the current document, e.g. ``"kb"`` or the uploaded file's key.
    """
    if st.session_state.get("chat_source") != source_id:
        st.session_state.messages = []
        st.session_state.chat_source = source_id


def main() -> None:
    """Draw the page: sidebar (mode, upload, clear chat), chat history and the question box."""
    st.set_page_config(page_title="Medical Chatbot", page_icon="🩺")
    st.title("🩺 Medical Chatbot")
    st.caption(DISCLAIMER)

    with st.sidebar:
        st.header("Options")
        mode = st.radio("Answer questions from", [MODE_KNOWLEDGE_BASE, MODE_UPLOAD])
        uploaded_file = None
        if mode == MODE_UPLOAD:
            uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
            st.caption(UPLOAD_NOTICE)
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

    if mode == MODE_UPLOAD and uploaded_file is None:
        st.session_state.pop("upload", None)  # file removed: drop its index from memory
        st.info("Upload a PDF in the sidebar, then ask questions about it.")
        st.stop()

    # Get the chain; show a friendly error instead of a stack trace for setup problems.
    try:
        if mode == MODE_UPLOAD:
            chain = get_upload_chain(uploaded_file)
            source_id = st.session_state.upload.key
        else:
            st.session_state.pop("upload", None)  # leaving upload mode: free the index
            chain = get_knowledge_base_chain()
            source_id = "kb"
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()
    if chain is None:  # the uploaded PDF was unusable; the reason is already on screen
        st.stop()

    reset_chat_if_source_changed(source_id)

    # Replay history (Streamlit reruns the whole script on every interaction).
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    placeholder = (
        "Ask a question about your PDF..." if mode == MODE_UPLOAD else "Ask a medical question..."
    )
    question = st.chat_input(placeholder)
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = ask(chain, question)
        except Exception as exc:  # noqa: BLE001  (network/quota/API errors must not crash the page)
            st.error(f"Something went wrong while generating the answer: {exc}")
            return

        st.markdown(answer.text)
        render_sources(answer.sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer.text, "sources": answer.sources}
    )


main()
