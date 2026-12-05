"""Data pipeline: PDFs -> text chunks -> embeddings -> FAISS index.

Two entry points feed the same chunking and indexing code:

* **Knowledge base** (from PDF files in ``data/raw``, saved to disk):  ``uv run medibot-ingest``
* **Uploaded PDF** (from bytes in memory, never saved):  :func:`build_upload_vectorstore`
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import DependencyError, PyPdfError

from medical_chatbot.config import settings
from medical_chatbot.embeddings import get_embeddings
from medical_chatbot.vectorstore import build_vectorstore, save_vectorstore

logger = logging.getLogger(__name__)


class UploadError(ValueError):
    """An uploaded PDF cannot be used. The message is written to be shown directly to the user."""


def load_pdf_documents(data_dir: Path) -> list[Document]:
    """Load every PDF in a folder (one Document per page).

    Args:
        data_dir: Folder that contains the ``*.pdf`` files.

    Returns:
        One ``Document`` per page, with ``source`` (file path) and ``page`` (0-based) metadata.
    """
    documents: list[Document] = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        documents.extend(PyPDFLoader(str(pdf_path)).load())
    return documents


def extract_pdf_pages(
    file_name: str,
    data: bytes,
    max_pages: int | None = None,
) -> list[Document]:
    """Read the text of an uploaded PDF straight from memory (no temporary files).

    Args:
        file_name: Name of the uploaded file. Stored as each page's ``source`` so the
            Sources panel can show it. Any folder part is removed.
        data: The raw bytes of the PDF.
        max_pages: Largest number of pages allowed. Defaults to ``settings.max_upload_pages``.

    Returns:
        One ``Document`` per page that contains text.

    Raises:
        UploadError: If the file is corrupt, password-protected, too long, or has no
            extractable text (for example a scanned document). The message is user-friendly.
    """
    limit = max_pages if max_pages is not None else settings.max_upload_pages
    name = Path(file_name).name or "uploaded.pdf"

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            # decrypt("") succeeds only for files with an empty user password.
            raise UploadError(
                f"'{name}' is password-protected. Remove the password and upload it again."
            )

        page_count = len(reader.pages)
        if page_count > limit:
            raise UploadError(
                f"'{name}' has {page_count} pages, but the limit is {limit}. "
                "Upload a shorter file, or the relevant part of it."
            )

        pages: list[Document] = []
        for index, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(page_content=text, metadata={"source": name, "page": index}))
    except UploadError:
        raise
    except (
        DependencyError
    ) as exc:  # e.g. AES-encrypted file but the 'cryptography' package is missing
        raise UploadError(f"'{name}' uses encryption that this app cannot read.") from exc
    except (PyPdfError, ValueError, OSError) as exc:
        raise UploadError(
            f"'{name}' could not be read. It may be corrupt, or not a real PDF file."
        ) from exc

    if not pages:
        raise UploadError(
            f"No text could be found in '{name}'. It is probably a scanned document (an image). "
            "Please upload a PDF with selectable text."
        )
    return pages


def split_into_chunks(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split pages into small overlapping chunks so retrieval returns focused passages.

    Args:
        documents: The pages to split.
        chunk_size: Maximum characters per chunk. Defaults to ``settings.chunk_size``.
        chunk_overlap: Characters shared by neighbouring chunks. Defaults to
            ``settings.chunk_overlap``.

    Returns:
        The chunks. Each keeps the ``source`` and ``page`` metadata of its page.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
    )
    return splitter.split_documents(documents)


def build_upload_vectorstore(
    file_name: str,
    data: bytes,
    embeddings: Embeddings,
    max_pages: int | None = None,
) -> FAISS:
    """Turn an uploaded PDF into an in-memory FAISS index (nothing is written to disk).

    Args:
        file_name: Name of the uploaded file (shown in the Sources panel).
        data: The raw bytes of the PDF.
        embeddings: The embedding model. Pass a shared, already-loaded one: loading a model
            per upload is slow.
        max_pages: Largest number of pages allowed. Defaults to ``settings.max_upload_pages``.

    Returns:
        A FAISS index over the PDF's text. Keep it per user (e.g. in ``st.session_state``);
        never in a cache shared between users.

    Raises:
        UploadError: If the PDF cannot be used (see :func:`extract_pdf_pages`).
    """
    pages = extract_pdf_pages(file_name, data, max_pages)
    chunks = split_into_chunks(pages)
    return build_vectorstore(chunks, embeddings)


def main() -> None:
    """Command-line entry point: index every PDF in ``data/raw`` and save it to disk.

    Raises:
        SystemExit: If ``data/raw`` contains no PDF files.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    data_dir = settings.raw_data_dir
    if not any(data_dir.glob("*.pdf")):
        raise SystemExit(f"No PDF files found in '{data_dir}'. Add your PDFs there and run again.")

    documents = load_pdf_documents(data_dir)
    logger.info("Loaded %d PDF pages from %s", len(documents), data_dir)

    chunks = split_into_chunks(documents)
    logger.info("Created %d text chunks", len(chunks))

    logger.info(
        "Embedding chunks with '%s' (first run downloads the model)...",
        settings.embedding_model_name,
    )
    db = build_vectorstore(chunks, get_embeddings())

    saved_to = save_vectorstore(db)
    logger.info("Vector store saved to %s", saved_to)


if __name__ == "__main__":
    main()
