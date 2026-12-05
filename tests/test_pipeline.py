from langchain_core.language_models.fake_chat_models import FakeListChatModel

from medical_chatbot.ingestion import split_into_chunks
from medical_chatbot.rag import ask, build_rag_chain, to_sources
from medical_chatbot.vectorstore import (
    build_vectorstore,
    load_vectorstore,
    save_vectorstore,
)


def test_split_respects_chunk_size(sample_pages):
    """Chunks never exceed the size limit and keep their page metadata."""
    chunks = split_into_chunks(sample_pages, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > len(sample_pages)
    assert all(len(c.page_content) <= 200 for c in chunks)
    # metadata (source, page) survives splitting, which the UI relies on
    assert all("page" in c.metadata for c in chunks)


def test_vectorstore_roundtrip(tmp_path, sample_pages, fake_embeddings):
    """An index saved to disk can be loaded back and searched."""
    chunks = split_into_chunks(sample_pages, chunk_size=200, chunk_overlap=20)
    db = build_vectorstore(chunks, fake_embeddings)
    path = save_vectorstore(db, tmp_path / "db")

    reloaded = load_vectorstore(fake_embeddings, path)
    assert len(reloaded.similarity_search("diabetes", k=2)) == 2


def test_load_missing_vectorstore_gives_helpful_error(tmp_path, fake_embeddings):
    """Loading a missing index explains how to build one."""
    try:
        load_vectorstore(fake_embeddings, tmp_path / "missing")
    except FileNotFoundError as exc:
        assert "medibot-ingest" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_to_sources_converts_zero_based_page(sample_pages):
    """Page numbers shown to users are 1-based and file names have no folder."""
    sources = to_sources(sample_pages)
    assert sources[0].page == 1 and sources[1].page == 2
    assert sources[0].file_name == "gale.pdf"


def test_full_chain_returns_answer_and_sources(sample_pages, fake_embeddings):
    """The whole chain returns the LLM answer plus the retrieved sources."""
    chunks = split_into_chunks(sample_pages, chunk_size=200, chunk_overlap=20)
    db = build_vectorstore(chunks, fake_embeddings)
    llm = FakeListChatModel(responses=["Blood sugar is too high."])

    chain = build_rag_chain(llm, db, top_k=3)
    answer = ask(chain, "What is diabetes?")

    assert answer.text == "Blood sugar is too high."
    assert len(answer.sources) == 3
    assert answer.sources[0].file_name == "gale.pdf"
