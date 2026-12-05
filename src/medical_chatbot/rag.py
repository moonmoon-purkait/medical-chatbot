"""RAG (Retrieval-Augmented Generation) pipeline.

For every question the pipeline does five simple steps:

    1. Take the user's question.
    2. Retrieve the top-k most similar chunks from the vector store.
    3. Join those chunks into one block of text (the "context").
    4. Fill the prompt with the context and the question, and send it to the LLM.
    5. Return the answer together with the chunks that were used (the "sources").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.vectorstores import VectorStore

from medical_chatbot.config import settings
from medical_chatbot.prompts import QA_PROMPT


@dataclass(frozen=True)
class Source:
    """One retrieved passage, in a UI-friendly form.

    Attributes:
        file_name: Name of the PDF the passage came from, e.g. ``"gale.pdf"``.
        page: 1-based page number, or ``None`` if the page is unknown.
        snippet: The passage text on a single line.
    """

    file_name: str
    page: int | None
    snippet: str


@dataclass(frozen=True)
class Answer:
    """The final result shown to the user.

    Attributes:
        text: The answer written by the LLM.
        sources: The passages the LLM was given to write that answer.
    """

    text: str
    sources: list[Source]


class RagResult(TypedDict):
    """The dictionary returned by the chain built in :func:`build_rag_chain`."""

    input: str
    context: list[Document]
    answer: str


def format_docs(documents: list[Document]) -> str:
    """Join retrieved chunks into the single text block the prompt expects.

    Args:
        documents: The chunks returned by the retriever.

    Returns:
        The text of every chunk, separated by a blank line.
    """
    return "\n\n".join(doc.page_content for doc in documents)


def build_rag_chain(
    llm: BaseChatModel,
    vectorstore: VectorStore,
    top_k: int | None = None,
) -> Runnable[dict[str, Any], RagResult]:
    """Create the RAG pipeline.

    Args:
        llm: The chat model that writes the answer (e.g. Gemini).
        vectorstore: The vector store to search (e.g. the FAISS index).
        top_k: How many chunks to retrieve per question. Defaults to
            ``settings.retriever_top_k``.

    Returns:
        A runnable. Call ``chain.invoke({"input": question})`` to get a
        :class:`RagResult` with the keys ``input``, ``context`` and ``answer``.
        Most callers should use :func:`ask` instead, which returns an :class:`Answer`.
    """
    k = top_k if top_k is not None else settings.retriever_top_k
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    prompt_and_llm = QA_PROMPT | llm | StrOutputParser()

    def run(inputs: dict[str, Any]) -> RagResult:
        """Answer one question: retrieve chunks, build the prompt, call the LLM.

        Args:
            inputs: A dict with the key ``"input"`` holding the question.

        Returns:
            A :class:`RagResult` with the question, the retrieved chunks and the answer.
        """
        question: str = inputs["input"]
        documents = retriever.invoke(question)
        answer = prompt_and_llm.invoke({"context": format_docs(documents), "input": question})
        return {"input": question, "context": documents, "answer": answer}

    return RunnableLambda(run)


def to_sources(documents: list[Document]) -> list[Source]:
    """Convert retrieved chunks into :class:`Source` objects for display.

    Args:
        documents: The chunks returned by the retriever. Each is expected to have
            ``source`` (file path) and ``page`` (0-based) in its metadata, but
            missing values are handled.

    Returns:
        One :class:`Source` per chunk, in the same order.
    """
    sources: list[Source] = []
    for doc in documents:
        page = doc.metadata.get("page")
        sources.append(
            Source(
                file_name=Path(doc.metadata.get("source", "unknown")).name,
                page=page + 1 if isinstance(page, int) else None,
                snippet=" ".join(doc.page_content.split()),
            )
        )
    return sources


def ask(chain: Runnable[dict[str, Any], RagResult], question: str) -> Answer:
    """Ask one question and return the answer with its sources.

    Args:
        chain: The pipeline created by :func:`build_rag_chain`.
        question: The user's question.

    Returns:
        An :class:`Answer` holding the LLM's text and the passages it was based on.
    """
    result = chain.invoke({"input": question})
    return Answer(text=result["answer"].strip(), sources=to_sources(result["context"]))
