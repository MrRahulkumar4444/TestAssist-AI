# TechAssist AI – Domain-Specific RAG Assistant for Technical Support

**TechAssist AI** is a modular, production-inspired Retrieval-Augmented Generation (RAG) assistant focused on Python programming, package management, virtual environments, debugging, common exceptions, and API troubleshooting.

It ingests multi-format technical documentation (`PDF`, `TXT`, `Markdown`, `DOCX`), indexes semantic embeddings in persistent **ChromaDB**, combines dense cosine similarity search with sparse **BM25** lexical search, applies multi-signal relevance reranking and near-duplicate removal, generates grounded answers with inline source citations, and enforces an explicit abstention mechanism when retrieved context falls below the relevance threshold.

---

## Key Features

- **Multi-Format Document Ingestion (`app/utils/document_parser.py`, `app/core/ingestion.py`)**
  - Supports `.pdf` (PyMuPDF), `.md` / `.markdown`, `.txt`, and `.docx` (python-docx).
  - Preserves document filenames, 1-based PDF page numbers, and Markdown/DOCX section headings.
  - Uses SHA-256 content hashing to prevent accidental duplicate ingestion.
  - Supports uploading, reindexing, and deleting documents at runtime.
- **Recursive Chunking & Semantic Embeddings (`app/core/chunking.py`, `app/core/embeddings.py`)**
  - Structure-aware `RecursiveTextSplitter` preserving code blocks and headings.
  - Configurable `SentenceTransformer` embeddings (default: `all-MiniLM-L6-v2`) with thread-safe LRU query embedding caching.
- **Persistent Vector Store & Hybrid Retrieval (`app/core/vector_store.py`, `app/core/retrieval.py`)**
  - Persistent `chromadb.PersistentClient` configured with `hnsw:space = cosine`.
  - Hybrid fusion of dense cosine similarity and `BM25Okapi` keyword scoring (with a small-corpus lexical fallback).
  - Query rewriting for conversational cleanup, abbreviation expansion, and follow-up resolution (`app/core/query_rewriting.py`).
  - Relevance reranking and Jaccard near-duplicate chunk removal (`app/core/reranking.py`).
  - Retrieval result caching automatically invalidated when the vector store version changes.
- **Hallucination Control & Modular LLM Generation (`app/core/prompt_templates.py`, `app/core/generation.py`)**
  - Supports Google Gemini via `google-genai` (`GEMINI_API_KEY` loaded from `.env`, never hardcoded or logged).
  - Automatically falls back to **Grounded Extractive Mode** when no API key is configured or an API error occurs.
  - Enforces similarity-threshold abstention when no indexed documentation meets relevance requirements.
- **Observability, Feedback & Evaluation (`app/utils/logger.py`, `app/evaluation/`)**
  - Secret-redacting logging filter (`SecretRedactionFilter`) plus SQLite-backed query telemetry, ingestion logs, and helpful/not-helpful feedback.
  - Quantitative evaluation suite measuring **Precision@K**, **Recall@K**, **MRR**, **HitRate@K**, **Retrieval Latency**, **Answer Relevance**, **Groundedness**, **Citation Coverage**, and **Abstention Accuracy**.
- **Modern SaaS Dashboard (`frontend/streamlit_app.py`)**
  - Light and dark themes, multi-session chat history, suggested technical questions, syntax-highlighted code blocks, expandable source citations with relevance scores, Knowledge Base manager, Analytics & Evaluation runner, and live Settings tuner.

---

## Architecture & RAG Workflow

```mermaid
flowchart LR
    Docs["Technical Docs<br/>(PDF, MD, TXT, DOCX)"] --> Parser["Document Parser<br/>& SHA-256 Dedupe"]
    Parser --> Splitter["Recursive Text Splitter<br/>(Chunk + Page/Section Metadata)"]
    Splitter --> Embedder["SentenceTransformer<br/>(all-MiniLM-L6-v2)"]
    Embedder --> Chroma["Persistent ChromaDB<br/>(Cosine Vector Store)"]
    Chroma --> BM25["BM25 Lexical Index"]

    User["User Query + History"] --> Rewriter["Query Rewriter"]
    Rewriter --> Hybrid["Hybrid Retriever<br/>(Dense Cosine + BM25 + Cache)"]
    Chroma --> Hybrid
    BM25 --> Hybrid
    Hybrid --> Reranker["Relevance Reranker<br/>& Deduplication"]
    Reranker --> Guard{"Score >= Threshold?"}
    Guard -- No --> Abstain["Explicit Abstention<br/>(No Hallucination)"]
    Guard -- Yes --> Prompt["Grounded Prompt Builder<br/>(System Rules + Context)"]
    Prompt --> LLM{"Gemini API<br/>Available?"}
    LLM -- Yes --> Gemini["Google Gemini Response<br/>+ Citations"]
    LLM -- No / Error --> Fallback["Grounded Extractive<br/>Fallback Response"]
    Gemini --> UI["Streamlit UI & Telemetry"]
    Fallback --> UI
    Abstain --> UI
```

### Project Structure

```text
techassist-ai/
├── app/
│   ├── main.py                      # FastAPI entrypoint & startup auto-indexing
│   ├── config.py                    # Pydantic settings & secret-masked config export
│   ├── schemas.py                   # Request/response Pydantic models
│   ├── api/
│   │   ├── chat.py                  # POST /api/chat, POST /api/chat/clear/{session_id}
│   │   ├── documents.py             # GET/POST/DELETE /api/documents
│   │   └── analytics.py             # /api/analytics, /api/settings, /api/evaluation/run
│   ├── core/
│   │   ├── chunking.py              # RecursiveTextSplitter
│   │   ├── embeddings.py            # EmbeddingService + LRU cache
│   │   ├── generation.py            # GeminiLLMProvider + GroundedFallbackProvider
│   │   ├── ingestion.py             # DocumentIngestionService
│   │   ├── pipeline.py              # End-to-end RAGPipeline orchestrator
│   │   ├── prompt_templates.py      # Grounded system prompt & context formatter
│   │   ├── query_rewriting.py       # Technical query cleaner & follow-up resolver
│   │   ├── reranking.py             # Multi-signal reranker & duplicate chunk filter
│   │   ├── retrieval.py             # HybridRetriever (Chroma cosine + BM25 + cache)
│   │   └── vector_store.py          # ChromaVectorStore wrapper
│   ├── evaluation/
│   │   ├── retrieval_metrics.py     # Precision@K, Recall@K, MRR, HitRate@K
│   │   ├── answer_evaluation.py     # Relevance, Groundedness, Citation Coverage
│   │   └── run_eval.py              # CLI & API evaluation runner
│   └── utils/
│       ├── document_parser.py       # PDF, MD, TXT, DOCX text extraction
│       └── logger.py                # Secret-redacting logger & SQLite ObservabilityStore
├── frontend/
│   └── streamlit_app.py             # Streamlit SaaS dashboard
├── data/
│   ├── documents/                   # Sample technical documentation (6 files, 4 formats)
│   └── chroma_db/                   # Persistent ChromaDB storage
├── evaluation/
│   └── test_queries.json            # Labeled evaluation dataset (in-domain + abstention)
├── tests/
│   ├── conftest.py
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_rag_pipeline.py
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Backend API | Python 3.13, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| RAG & Retrieval | Sentence Transformers (`all-MiniLM-L6-v2`), `rank-bm25`, custom `RecursiveTextSplitter` & `RelevanceReranker` |
| Vector Database | ChromaDB (`PersistentClient`, cosine distance) |
| LLM Integration | Google Gemini (`google-genai`) + deterministic Grounded Extractive Fallback |
| Document Parsing | PyMuPDF (`pymupdf`), `python-docx` |
| Frontend | Streamlit, Pandas, HTTPX |
| Observability & Testing | SQLite, Python `logging`, Pytest |
| Packaging & Deployment | Docker, Docker Compose |

---

## Setup & Running Locally

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` inside `.env` to enable Google Gemini responses. If `GEMINI_API_KEY` is left blank, TechAssist AI runs cleanly in **Grounded Extractive Fallback** mode.

### 3. Run the FastAPI Backend

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

On startup, the backend initializes persistent ChromaDB and automatically indexes any unindexed files in `data/documents/`.
Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run the Streamlit Frontend

In a second terminal (with `.venv` activated):

```bash
streamlit run frontend/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## Running with Docker

```bash
cp .env.example .env
# Optionally add your GEMINI_API_KEY in .env
docker compose up --build
```

- FastAPI Backend: `http://localhost:8000` (Swagger UI at `/docs`)
- Streamlit Frontend: `http://localhost:8501`

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check, vector DB stats, and active LLM mode |
| `POST` | `/api/chat` | Submit a technical query and receive grounded answer + source citations |
| `POST` | `/api/chat/clear/{session_id}` | Clear conversation history for a session |
| `GET` | `/api/documents` | List indexed documents and ChromaDB statistics |
| `POST` | `/api/documents/upload` | Upload and index `.pdf`, `.txt`, `.md`, or `.docx` files |
| `POST` | `/api/documents/reindex` | Scan `data/documents/` and ingest unindexed files |
| `DELETE` | `/api/documents/{identifier}` | Remove a document by `doc_id` or filename |
| `GET` | `/api/analytics` | Query latency, cache stats, feedback counts, and activity logs |
| `POST` | `/api/analytics/feedback` | Record `helpful` / `not_helpful` rating for a `query_id` |
| `GET` | `/api/settings` | Inspect non-sensitive runtime settings |
| `PATCH` | `/api/settings` | Update `top_k`, `similarity_threshold`, `hybrid_search_alpha`, etc. |
| `POST` | `/api/evaluation/run` | Execute evaluation suite against `evaluation/test_queries.json` |

---

## Testing & Evaluation Results

### Automated Tests

```bash
pytest -v
```

Latest verified test run: **9 passed in 6.81s** (`tests/test_ingestion.py`, `tests/test_retrieval.py`, `tests/test_rag_pipeline.py`).

### Measured Evaluation Metrics

Run the evaluation pipeline against the 6 sample technical documents (`data/documents/`) and 10 labeled queries (`evaluation/test_queries.json`: 8 in-domain queries + 2 out-of-context abstention queries) using `all-MiniLM-L6-v2` and Grounded Extractive mode:

```bash
python -m app.evaluation.run_eval
```

Actual measured output (`K = 5`, `similarity_threshold = 0.42`):

| Metric | Measured Value | Notes |
| --- | --- | --- |
| `Precision@5` | `0.7292` | Fraction of top-5 unique retrieved docs matching expected docs |
| `Recall@5` | `1.0000` | All 8 in-domain queries retrieved their target document |
| `MRR` | `1.0000` | Every in-domain query ranked the expected document at position #1 |
| `HitRate@5` | `1.0000` | 8/8 in-domain queries hit target doc |
| `Avg Retrieval Latency` | `2816.50 ms` (`~21.6 ms` warm) | First query includes one-time `all-MiniLM-L6-v2` model load; subsequent queries take `18.5–28.3 ms` |
| `Avg Answer Relevance` | `0.8333` | Keyword coverage across in-domain answers (extractive mode) |
| `Avg Groundedness` | `0.8887` | Non-boilerplate answer token overlap with retrieved chunks |
| `Avg Citation Coverage` | `0.9375` | Source filename citation rate |
| `Abstention Accuracy` | `1.0000` | Correctly abstained on both out-of-context queries (cookies & Cisco BGP) |

---

## UI Screenshots

> Add screenshots of your local run here once captured:
> - **Chat & Source Citations View:** `docs/screenshots/chat_view.png`
> - **Knowledge Base Dashboard:** `docs/screenshots/knowledge_base.png`
> - **Analytics & Evaluation Dashboard:** `docs/screenshots/analytics.png`

---

## Limitations & Future Improvements

- **Cold-start embedding load:** The first query loads `all-MiniLM-L6-v2` lazily; adding an optional startup warm-up call eliminates first-query latency.
- **Cross-encoder reranking:** The current reranker uses a fast deterministic multi-signal lexical/section scorer; adding an optional Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) can further improve precision on larger corpora.
- **Persistent chat storage:** Chat sessions are currently stored in backend memory and Streamlit session state; persisting sessions in SQLite would enable cross-restart chat history.
- **Semantic chunking for long code blocks:** Very long code examples exceeding `chunk_size` are split across boundaries; AST-aware or code-fence-aware splitting is a natural next step.
