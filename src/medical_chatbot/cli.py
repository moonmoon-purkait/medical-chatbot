"""Terminal chat, handy for quick testing without the web UI.

Run:  uv run medibot-chat
"""

from __future__ import annotations

from medical_chatbot.embeddings import get_embeddings
from medical_chatbot.llm import get_llm
from medical_chatbot.rag import ask, build_rag_chain
from medical_chatbot.vectorstore import load_vectorstore


def main() -> None:
    """Run an interactive question-and-answer loop over the knowledge base until the user quits."""
    chain = build_rag_chain(get_llm(), load_vectorstore(get_embeddings()))
    print("Medical chatbot ready. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break

        answer = ask(chain, question)
        print(f"\nBot: {answer.text}\n")
        for i, src in enumerate(answer.sources, start=1):
            page = f", page {src.page}" if src.page else ""
            print(f"  [{i}] {src.file_name}{page}")
        print()


if __name__ == "__main__":
    main()
