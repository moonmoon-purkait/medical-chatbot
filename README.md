# Medical Chatbot

A medical Q&A chatbot that answers **from already available PDFs or runtime shared PDFs**, built with RAG (Retrieval-Augmented Generation), LangChain, FAISS, Google Gemini API and Streamlit.

This repository provides an end-to-end pipeline, including:

- PDF ingestion and chunking
- Embedding and FAISS vector search
- Answer generation with source citations
- A Streamlit web app with two modes (knowledge base and uploaded PDF)
- A terminal chat
- Offline tests
- Reproducible environments using uv

> **Disclaimer:** This project is for information only. It is **not** a substitute for professional medical advice. Please consult a doctor for health decisions.

## Features

- Chat with a medical knowledge base (for example, the Gale Encyclopedia of Medicine)
- Upload your own PDF and ask questions about it
- Every answer shows its sources (file name, page and passage)
- Answers only from the retrieved context, and says "I don't know" otherwise
- Uploaded PDFs stay in memory for your session and are never saved to disk
- Friendly errors for scanned, password-protected, corrupt or over-long PDFs
- Google Gemini as the LLM (free tier works)
- Local embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Dependency management using uv

## How it works

```
PDFs --> chunks --> embeddings --> FAISS index            (once: uv run medibot-ingest)
question --> top-k chunks --> Gemini --> answer + sources (every question)
```

The web app has two modes, chosen in the sidebar:

| Mode | Answers from | Index |
|---|---|---|
| **Medical knowledge base** | PDFs in `data/raw/`, indexed with `medibot-ingest` | Saved on disk, shared by everyone |
| **My uploaded PDF** | A PDF you upload in the sidebar | Built in memory, private to your session |

## Installation

Clone the repository.

```bash
git clone https://github.com/<username>/medical-chatbot.git
cd medical-chatbot
```

Install all dependencies (requires [uv](https://docs.astral.sh/uv/) and Python 3.11+).

```bash
uv sync
```

## Gemini API Key

1. Open [Google AI Studio](https://aistudio.google.com) and sign in.
2. Create or copy a free API key.
3. Copy the example environment file and paste your key.

```bash
cp .env.example .env
```

```
GOOGLE_API_KEY=your_real_key_here
```

## Prepare the Knowledge Base

Put your PDFs in `data/raw/`, then build the FAISS index. The first run downloads the embedding model.

```bash
uv run medibot-ingest
```

Example output:

```
INFO: Loaded 4505 PDF pages from data/raw
INFO: Created 12000 text chunks
INFO: Embedding chunks with 'sentence-transformers/all-MiniLM-L6-v2' (first run downloads the model)...
INFO: Vector store saved to vectorstore/db_faiss
```

> The upload mode does not need this step. Only the knowledge-base mode does.

## Run the App

Run from the project root so the settings in `.streamlit/config.toml` are picked up.

```bash
uv run streamlit run src/medical_chatbot/app.py
```

Then open http://localhost:8501.

### Ask questions about your own PDF

1. In the sidebar, choose **My uploaded PDF**.
2. Upload a PDF.
3. Wait for indexing to finish, then ask questions in the chat box.

Notes:

- Changing the file or switching mode clears the chat, so answers never mix between documents.
- Removing the file or switching mode frees its index from memory.
- PDFs must contain selectable text. Scanned documents (images) are rejected with a clear message.

## Terminal Chat

Chat with the knowledge base without the web UI.

```bash
uv run medibot-chat
```

Example output:

```
You: What is diabetes?

Bot: Diabetes is a condition in which blood sugar is too high...

  [1] gale.pdf, page 412
  [2] gale.pdf, page 413
  [3] gale.pdf, page 415
```

## Tests

The tests run offline and need no API key or model download.

```bash
uv run pytest
```

They cover chunking, the vector store, the RAG chain, PDF upload handling (including scanned, encrypted and corrupt files) and the Streamlit UI.

## License

This project is released under the MIT License.