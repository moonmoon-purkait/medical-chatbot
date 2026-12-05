"""Smoke tests for the Streamlit UI using Streamlit's built-in AppTest."""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pdf_helpers import make_blank_pdf, make_text_pdf
from streamlit.testing.v1 import AppTest

from medical_chatbot.ingestion import build_upload_vectorstore, split_into_chunks
from medical_chatbot.vectorstore import build_vectorstore

APP_FILE = str(Path(__file__).resolve().parents[1] / "src" / "medical_chatbot" / "app.py")
KB_MODE = "Medical knowledge base"
UPLOAD_MODE = "My uploaded PDF"


class FakeUpload:
    """Stands in for the object ``st.file_uploader`` returns (only what the app uses)."""

    def __init__(self, name: str, data: bytes):
        """Store the file name and its bytes."""
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        """Return the file's bytes, like ``UploadedFile.getvalue``."""
        return self._data


@pytest.fixture
def patch_models(monkeypatch, fake_embeddings):
    """Replace the LLM and embeddings with offline fakes; returns the fake LLM used."""
    fake_llm = FakeListChatModel(responses=["Blood sugar is too high."] * 10)
    # The app imports these names when it runs, so patching the source modules is enough.
    monkeypatch.setattr("medical_chatbot.llm.get_llm", lambda: fake_llm)
    monkeypatch.setattr("medical_chatbot.embeddings.get_embeddings", lambda: fake_embeddings)
    return fake_llm


def start_upload_mode(monkeypatch, upload) -> AppTest:
    """Open the app in "My uploaded PDF" mode with ``upload`` (or ``None``) as the chosen file."""
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **k: upload)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.sidebar.radio[0].set_value(UPLOAD_MODE).run()
    return at


def test_app_shows_friendly_error_when_not_set_up(monkeypatch):
    """Without an API key the page shows a clear message, not a stack trace."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    at = AppTest.from_file(APP_FILE, default_timeout=30).run()

    assert not at.exception
    assert any("GOOGLE_API_KEY" in e.value for e in at.error)


def test_app_answers_and_shows_sources(monkeypatch, sample_pages, fake_embeddings, patch_models):
    """Knowledge-base mode (the default) answers a question and lists 3 sources."""
    db = build_vectorstore(split_into_chunks(sample_pages, 200, 20), fake_embeddings)
    monkeypatch.setattr("medical_chatbot.vectorstore.load_vectorstore", lambda _emb, path=None: db)

    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not at.exception, at.exception
    assert at.sidebar.radio[0].value == KB_MODE

    at.chat_input[0].set_value("What is diabetes?").run()

    assert not at.exception, at.exception
    rendered = [m.markdown[0].value for m in at.chat_message if m.markdown]
    assert "What is diabetes?" in rendered
    assert "Blood sugar is too high." in rendered
    assert len(at.expander) == 1 and "Sources (3)" in at.expander[0].label


def test_upload_mode_asks_for_a_file_first(monkeypatch, patch_models):
    """With no file chosen, the page prompts for one and offers no chat box."""
    at = start_upload_mode(monkeypatch, upload=None)

    assert not at.exception, at.exception
    assert any("Upload a PDF" in i.value for i in at.info)
    assert len(at.chat_input) == 0


def test_upload_mode_answers_from_the_uploaded_pdf(monkeypatch, patch_models):
    """An uploaded PDF is indexed and answers cite the uploaded file name and page."""
    pdf = FakeUpload("report.pdf", make_text_pdf(["Diabetes means high blood sugar"]))
    at = start_upload_mode(monkeypatch, pdf)
    assert not at.exception, at.exception

    at.chat_input[0].set_value("What is diabetes?").run()

    assert not at.exception, at.exception
    rendered = [m.markdown[0].value for m in at.chat_message if m.markdown]
    assert "Blood sugar is too high." in rendered
    assert "report.pdf, page 1" in at.expander[0].markdown[0].value


def test_same_file_is_embedded_only_once(monkeypatch, patch_models):
    """Streamlit reruns on every click, so a file must not be re-embedded for each question."""
    calls = []

    def counting_build(name, data, embeddings, max_pages=None):
        calls.append(name)
        return build_upload_vectorstore(name, data, embeddings, max_pages)

    monkeypatch.setattr("medical_chatbot.ingestion.build_upload_vectorstore", counting_build)
    pdf = FakeUpload("report.pdf", make_text_pdf(["Diabetes means high blood sugar"]))
    at = start_upload_mode(monkeypatch, pdf)

    at.chat_input[0].set_value("First question").run()
    at.chat_input[0].set_value("Second question").run()

    assert not at.exception, at.exception
    assert calls == ["report.pdf"]


def test_changing_the_file_clears_the_chat(monkeypatch, patch_models):
    """Answers about the old PDF must not stay on screen after a different PDF is chosen."""
    current = {"file": FakeUpload("a.pdf", make_text_pdf(["Document A text"]))}
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **k: current["file"])
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.sidebar.radio[0].set_value(UPLOAD_MODE).run()
    at.chat_input[0].set_value("Question about A").run()
    assert len(at.chat_message) == 2

    current["file"] = FakeUpload("b.pdf", make_text_pdf(["Document B text"]))
    at.run()

    assert not at.exception, at.exception
    assert len(at.chat_message) == 0


def test_scanned_pdf_shows_error_and_no_chat(monkeypatch, patch_models):
    """A PDF without text shows a clear message instead of a chat that answers "I don't know"."""
    at = start_upload_mode(monkeypatch, FakeUpload("scan.pdf", make_blank_pdf()))

    assert not at.exception, at.exception
    assert any("scanned" in e.value for e in at.error)
    assert len(at.chat_input) == 0


def test_upload_index_is_private_to_the_session_not_the_shared_cache(monkeypatch, patch_models):
    """The upload chain lives in session_state; only the model objects may be shared."""
    pdf = FakeUpload("private.pdf", make_text_pdf(["Patient data"]))
    at = start_upload_mode(monkeypatch, pdf)

    assert not at.exception, at.exception
    assert at.session_state["upload"].chain is not None
