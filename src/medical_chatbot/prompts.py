"""Prompt templates."""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """\
Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, just say that you don't know. Don't try to make up an answer.
Don't provide anything outside of the given context.
Start the answer directly. No small talk please.

Context:
{context}"""

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ]
)
