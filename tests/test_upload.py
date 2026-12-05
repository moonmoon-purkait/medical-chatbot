"""Tests for reading an uploaded PDF from memory."""

import pytest
from pdf_helpers import make_blank_pdf, make_encrypted_pdf, make_text_pdf

from medical_chatbot.ingestion import (
    UploadError,
    build_upload_vectorstore,
    extract_pdf_pages,
)
from medical_chatbot.rag import to_sources


def test_extract_sets_source_and_zero_based_pages():
    """Each page becomes one Document whose source is the uploaded file name."""
    data = make_text_pdf(["Hemoglobin is 13.5 g/dL", "Glucose is 95 mg/dL"])

    pages = extract_pdf_pages("lab.pdf", data)

    assert [p.metadata for p in pages] == [
        {"source": "lab.pdf", "page": 0},
        {"source": "lab.pdf", "page": 1},
    ]
    assert "Hemoglobin" in pages[0].page_content


def test_extract_skips_empty_pages_but_keeps_real_page_numbers():
    """A blank page in the middle is dropped; the last page still reports page index 2."""
    pages = extract_pdf_pages("lab.pdf", make_text_pdf(["First", "", "Third"]))

    assert [p.metadata["page"] for p in pages] == [0, 2]


def test_extract_removes_folder_from_file_name():
    """Only the bare file name is stored, never a path."""
    pages = extract_pdf_pages("../../etc/report.pdf", make_text_pdf(["Hello"]))

    assert pages[0].metadata["source"] == "report.pdf"


def test_scanned_pdf_gives_clear_error():
    """A PDF with no text layer must not silently produce an empty index."""
    with pytest.raises(UploadError, match="scanned"):
        extract_pdf_pages("scan.pdf", make_blank_pdf(2))


def test_password_protected_pdf_gives_clear_error():
    """An encrypted PDF is reported as password-protected."""
    with pytest.raises(UploadError, match="password"):
        extract_pdf_pages("secret.pdf", make_encrypted_pdf())


def test_corrupt_file_gives_clear_error():
    """Bytes that are not a PDF produce a friendly error instead of a stack trace."""
    with pytest.raises(UploadError, match="could not be read"):
        extract_pdf_pages("fake.pdf", b"this is not a pdf")


def test_empty_file_gives_clear_error():
    """A zero-byte upload is handled like any other unreadable file."""
    with pytest.raises(UploadError, match="could not be read"):
        extract_pdf_pages("empty.pdf", b"")


def test_too_many_pages_gives_clear_error():
    """Files over the page limit are rejected before any text is extracted."""
    with pytest.raises(UploadError, match="limit is 2"):
        extract_pdf_pages("long.pdf", make_text_pdf(["a", "b", "c"]), max_pages=2)


def test_build_upload_vectorstore_is_searchable_and_shows_file_name(fake_embeddings):
    """The in-memory index can be searched and its results show the uploaded file's name."""
    data = make_text_pdf(["Metformin lowers blood sugar", "Inhalers treat asthma"])

    db = build_upload_vectorstore("leaflet.pdf", data, fake_embeddings)
    sources = to_sources(db.similarity_search("metformin", k=2))

    assert len(sources) == 2
    assert {s.file_name for s in sources} == {"leaflet.pdf"}
    assert {s.page for s in sources} == {1, 2}
