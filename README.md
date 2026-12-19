# ThreadRAG — Email and Attachment Retrieval Prototype

ThreadRAG explores retrieval-augmented question answering over email threads and their attachments. The retrieval modules include BM25 keyword search, FAISS vector search, sentence-transformer embeddings, thread-aware filtering, short conversational memory and citation-oriented answer assembly.

> **Maturity and verification:** Research prototype / work in progress. The repository currently contains integration inconsistencies between the Streamlit entry points and the RAG pipeline, and the dependency manifest does not yet list every imported runtime package. The project should not be presented as a verified end-to-end working demo until those issues are resolved.

## Intended capabilities

- Parse email messages and extract supported attachments.
- Build a local document index with message/thread metadata.
- Combine BM25 and FAISS retrieval.
- Restrict retrieval to the selected email thread unless cross-thread search is explicitly enabled.
- Rewrite follow-up questions using short session memory.
- Return evidence-oriented answers with message and attachment-page citations.
- Record per-turn traces for debugging and evaluation.

## Architecture

```mermaid
flowchart TD
    A[Email messages and attachments] --> B[Parsing and chunking]
    B --> C[Embedding and keyword indexes]
    C --> D[Thread-aware hybrid retrieval]
    E[User question and session memory] --> F[Query rewrite]
    F --> D
    D --> G[Evidence selection]
    G --> H[Citation-oriented answer]
    H --> I[Trace log]
```

## Repository map

- `utils/email_parser.py` — email parsing and thread metadata.
- `utils/attachment_parser.py` — PDF, DOCX and HTML attachment text extraction.
- `retriever.py` — BM25 and FAISS retrieval.
- `memory.py` — session state and follow-up query memory.
- `rag_pipeline.py` — retrieval and answer assembly.
- `api.py` — FastAPI endpoints.
- `app.py`, `ingest.py` — Streamlit entry-point experiments.
- `DATASET.md` — Enron dataset preparation notes.

## Current setup status

The current `requirements.txt` is incomplete relative to imports in the repository (for example FastAPI, FAISS, BM25, email parsing and document parsing dependencies). The Streamlit entry points also need alignment with the current `RAGPipeline` interface. For that reason, a copy-paste "quick start" would be misleading at this stage.

The intended dataset is a small, locally prepared Enron Email Dataset slice. Read [DATASET.md](DATASET.md) before preparing any data. Do not commit private email data or sensitive attachments.

## Limitations and next engineering steps

1. Reconcile the Streamlit entry point with the current `RAGPipeline` method signatures.
2. Complete and pin the dependency manifest, then test installation in a clean Python 3.11 environment.
3. Provide a deterministic, documented indexing command and a small synthetic test fixture.
4. Add automated tests for thread isolation, citations and retrieval quality.
5. Capture real UI screenshots only after the application is running successfully.

No public deployment is advertised. The repository is useful as a design/research artefact, but it is not yet a verified live product.

## Author

Sravan Kumar Jetangula
