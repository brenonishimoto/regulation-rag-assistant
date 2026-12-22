# Regulation RAG Assistant

[![CI](https://github.com/brenonishimoto/regulation-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/brenonishimoto/regulation-rag-assistant/actions/workflows/ci.yml)

🇺🇸 **English** | [🇧🇷 Português (BR)](README.pt-BR.md)

A production-oriented AI assistant for analyzing **long, dense PDFs (RFPs, regulations, and contracts)** with **zero hallucination**. Every answer must cite the exact **document filename**, **page number**, and **verbatim quote** that proves it. If the answer is not explicitly in the documents, the system refuses to guess (`found_in_context: false`, `citations: []`).

---

## Why This Project Exists

Standard LLMs answer from memory. When asked about private contracts, bidding rules, or internal regulations they have never seen, they often invent plausible-sounding clauses (**hallucinations**).

This project solves that with **RAG (Retrieval-Augmented Generation)** — think of it as an **open-book exam with mandatory citations**:
1. First, the system searches your PDFs to find only the exact paragraphs relevant to the question.
2. Then, it hands **only those excerpts** to Google Gemini with strict rules: *"Answer exclusively from these excerpts, copy the exact quote, and cite the filename and page number. If it's not here, say so."*

---

## How It Works (Step by Step)

The system is organized into **three clear pipelines** (mirroring the folders inside `src/`):

### 1. Ingestion — Reading & Indexing PDFs (`src/ingestion/`)
Before answering questions, the assistant processes and indexes your documents locally:
- **Page-by-page extraction ([`loader.py`](src/ingestion/loader.py)):** Opens each PDF with `PyMuPDF` and extracts text page by page while tagging every page with its `doc_name` and `page_number`.
- **Smart overlapping chunking ([`chunker.py`](src/ingestion/chunker.py)):** Long PDFs cannot be sent to an LLM all at once, so each page is split into ~800-character blocks (*chunks*) with a 150-character *overlap* between consecutive blocks. That overlap prevents important legal clauses or exceptions from being sliced in half at a boundary. Each chunk gets a deterministic `UUIDv5` ID so re-ingesting an updated PDF cleanly replaces old chunks without creating duplicates.
- **Dual indexing ([`pipeline.py`](src/ingestion/pipeline.py)):** Every chunk is saved in **two complementary local indexes**:
  1. **Qdrant (Vector Index):** Turns text into numeric vectors (*embeddings* via `intfloat/multilingual-e5-small`) so the system can search by **meaning and synonyms**.
  2. **BM25 (Lexical Index):** Persisted as a human-readable JSON index (`storage/bm25_index.json`) with accent-folding tokenization so the system can search by **exact keywords, section numbers, and statutes**.

### 2. Retrieval — Finding the Exact Evidence (`src/retrieval/`)
When a user asks a question, retrieval happens in two stages (fast recall first, high precision second):
- **Hybrid Search + RRF ([`hybrid_search.py`](src/retrieval/hybrid_search.py)):** Runs Qdrant (semantic search) and BM25 (exact keyword search) side by side — both respecting an optional `doc_name` filter. Why both? Vector search matches paraphrases (*"late fee"* ↔ *"moratory penalty"*), while BM25 nails exact identifiers (*"Section 14.2"*, *"Law 14.133/2021"*). **Reciprocal Rank Fusion (RRF)** combines both rankings into a single Top-15 shortlist, boosting passages that rank well in both searches.
- **Cross-Encoder Reranking ([`reranker.py`](src/retrieval/reranker.py)):** A neural Cross-Encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) reads each of the 15 candidate chunks *together* with the user's question to assign a fine-grained relevance score and keep only the **Top-5**.
  - **Safety Guardrail #1 (Pre-LLM Gate):** If no chunk passes `RERANK_SCORE_THRESHOLD`, the pipeline stops immediately and returns an explicit refusal — zero LLM cost and zero risk of hallucination.

### 3. Generation — Grounded Answers, Guardrails & Cache (`src/generation/`)
With the Top-5 verified excerpts ready, the generation layer produces an auditable JSON response:
- **Strict Pydantic Contract ([`schemas.py`](src/generation/schemas.py)):** Enforces that every response contains `answer`, `found_in_context`, `confidence`, and `citations` (`document`, `page`, `quote`). Model validators reject contradictions (e.g., `found_in_context=True` with empty citations, or `found_in_context=False` with citations).
- **Grounded Gemini Call + Post-LLM Verification ([`rag_chain.py`](src/generation/rag_chain.py)):** Calls Google Gemini (`gemini-3.5-flash-lite` by default, configurable via `.env`, with automatic retry and optional fallback model on `429/5xx` errors) using `temperature=0.0` and `response_schema=RAGResponse`.
  - **Safety Guardrail #2 (Post-LLM Audit):** Before returning the answer, the code verifies that every cited `(document, page)` actually came from the retrieved chunks. If the LLM copied a real verbatim quote but transposed the page number, the true page is recovered automatically; if no verifiable citation remains, the answer is downgraded to an explicit refusal.
- **Persistent Query Cache (`QueryCache`):** Repeated questions (normalized for accents/punctuation) are served instantly from `storage/query_cache.json` (`cache_hit: true`) at zero latency/API cost, and affected cache entries are automatically invalidated whenever a PDF is re-ingested.

### Two Ways to Use It (`src/cli.py` & `src/api/main.py`)
- **Interactive CLI Chat ([`src/cli.py`](src/cli.py)):** Run `python -m src.cli start`, pick a PDF from a numbered menu (unindexed PDFs are indexed automatically), and start asking questions directly in the terminal.
- **REST API ([`src/api/main.py`](src/api/main.py)):** Run `uvicorn src.api.main:app --reload` to expose `/health`, `/ingest`, and `/query` with Swagger UI and per-stage latency telemetry (`retrieval_ms`, `rerank_ms`, `generation_ms`, `total_ms`).

---

## Architecture

### Mermaid Diagram

```mermaid
flowchart LR
    subgraph Ingest ["1. Ingestion Pipeline (CLI or POST /ingest)"]
        PDF["PDFs (data/pdfs or upload)"] --> Loader["PyMuPDF Loader\n(page-by-page)"]
        Loader --> Chunker["TextChunker\n(overlap + UUIDv5)"]
        Chunker --> E5Doc["multilingual-e5-small\n('passage: ')"]
        E5Doc --> Qdrant[("Qdrant Local\n(storage/qdrant)")]
        Chunker --> BM25[("BM25 JSON Index\n(storage/bm25_index.json)")]
    end

    subgraph Query ["2. Query Pipeline (CLI or POST /query)"]
        Q["Question + optional filter (doc_name)"] --> Cache{"Query Cache\nhit?"}
        Cache -- "Yes" --> FastOut["Cached Response\n(cache_hit=true)"]
        Cache -- "No" --> E5Q["multilingual-e5-small\n('query: ')"]
        E5Q --> Vec["Vector Search\n(Qdrant Top-K)"]
        Cache -- "No" --> Lex["Lexical Search\n(BM25 Top-K)"]
        Vec --> RRF["Reciprocal Rank Fusion\n(RRF)"]
        Lex --> RRF
        RRF --> Rerank["Cross-Encoder Reranker\n(mmarco-mMiniLMv2)"]
        Rerank --> Gate{"Passes threshold?"}
        Gate -- "No" --> Refuse["Pre-LLM Explicit Refusal\n(zero generation cost)"]
        Gate -- "Yes" --> Gemini["Google Gemini\n(Structured Output JSON)"]
        Gemini --> Verify["Citation Provenance Check\n& Pydantic Validation"]
    end
```

### Text Flow

```text
[PDFs] -> PyMuPDF (doc_name, page) -> TextChunker (800 chars, overlap 150)
                                           |
                       +-------------------+-------------------+
                       v                                       v
           Qdrant Local (E5 Cosine)                 BM25 Index (JSON, multilingual)
                       |                                       |
                       +-------------------+-------------------+
                                           v
                        Reciprocal Rank Fusion (RRF, k=60)
                                           v
                    Cross-Encoder Reranker (Top-15 -> Top-5)
                                           v
              Google Gemini (temperature=0.0, response_schema=RAGResponse)
                                           v
           Citation Audit (document, page, quote) -> Strict JSON + Query Cache
```

---

## Tech Stack

| Layer | Technology | Why It Was Chosen |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Modular, strongly typed code without heavy orchestration frameworks |
| **PDF Extraction** | `pymupdf` | Fast, reliable page-by-page text extraction preserving metadata |
| **Embeddings (Multilingual)** | `intfloat/multilingual-e5-small` | Strong PT-BR/EN semantic retrieval using asymmetric `passage:` / `query:` prefixes |
| **Vector Search** | `qdrant-client` (local on disk) | Zero-infrastructure local persistence with exact `doc_name` payload filters |
| **Lexical Search** | `rank-bm25` | Exact matching for clause numbers, laws, acronyms, and monetary terms |
| **Rank Fusion** | Reciprocal Rank Fusion (RRF) | Scale-invariant merging of cosine similarity and BM25 rankings |
| **Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Joint `(query, passage)` attention for high Top-5 precision + cutoff gate |
| **LLM + Structured Output** | `google-genai` (`gemini-3.5-flash-lite`) + `pydantic` | Strict JSON schema enforcement, low latency, retry & fallback support |
| **API & Interactive CLI** | `fastapi`, `uvicorn`, `rich` | Dual UX: terminal chat mode for humans + REST API for integrations |
| **Quality, Tests & CI** | `pytest`, `httpx`, `ruff`, GitHub Actions | Automated unit/API/CLI tests with mocks + linting on Python 3.11 & 3.12 |

---

## Project Structure

```text
regulation-rag-assistant/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI (Ruff + Pytest on Python 3.11 & 3.12)
├── .env.example                 # Environment variable template (no secrets)
├── .gitignore                   # Ignores .env, data/, storage/, venvs, and caches
├── pyproject.toml               # Pytest and Ruff configuration
├── requirements.txt             # Python dependencies
├── README.md                    # Main documentation (English)
├── README.pt-BR.md              # Portuguese documentation (PT-BR)
├── data/
│   └── pdfs/                    # Local test PDFs (gitignored)
├── storage/                     # Local Qdrant, BM25 index, and query cache (gitignored)
├── src/
│   ├── config.py                # Typed settings (pydantic-settings) and logging setup
│   ├── ingestion/
│   │   ├── loader.py            # Page-by-page PDF extraction with PyMuPDF
│   │   ├── chunker.py           # Recursive overlap chunking with deterministic UUIDv5 IDs
│   │   └── pipeline.py          # Idempotent ingestion orchestrator (PDF -> Qdrant + BM25)
│   ├── retrieval/
│   │   ├── hybrid_search.py     # Qdrant + BM25 + RRF + E5 EmbeddingModel
│   │   └── reranker.py          # Cross-Encoder reranker + relevance threshold gate
│   ├── generation/
│   │   ├── schemas.py           # Strict Pydantic contracts (RAGResponse, Citation, DTOs)
│   │   └── rag_chain.py         # Grounded prompt, Gemini retries/fallback, audit & QueryCache
│   ├── api/
│   │   └── main.py              # FastAPI app (/health, /ingest, /query)
│   └── cli.py                   # Interactive CLI chat mode (`python -m src.cli start`)
└── tests/
    ├── test_chunker.py          # Chunker, overlap, and metadata unit tests
    ├── test_hybrid_search.py    # BM25, RRF, document filter, and reranker unit tests
    ├── test_schemas.py          # Pydantic validation, cache, and anti-hallucination tests
    ├── test_api.py              # FastAPI endpoint tests with mocked Qdrant & Gemini
    └── test_cli.py              # Interactive CLI chat mode unit tests
```

---

## Getting Started

### 1. Create and activate the virtual environment (`.venv`)

First, create the isolated virtual environment in the project root:

```bash
python -m venv .venv
```

Then activate it according to your terminal:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  > If PowerShell blocks script execution, run once: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
- **Windows (Command Prompt / CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows (Git Bash):**
  ```bash
  source .venv/Scripts/activate
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Once active, your terminal prompt will display `(.venv)`. To deactivate it later, run `deactivate`.

### 2. Install dependencies

With `.venv` active, install all required packages:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey):

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS / Git Bash:**
```bash
cp .env.example .env
```

> Never commit `.env` or API keys. `.gitignore` already excludes `.env`, `data/`, and `storage/`.

### 4. Choose how to run

#### Option A — Interactive Chat Mode (Recommended for direct use)

Place your PDFs inside `data/pdfs/` (or provide any file path inside the chat) and start interactive mode with a single command:

```bash
python -m src.cli start
```

Or open a specific PDF directly:

```bash
python -m src.cli start --doc rfp_cloud_2026.pdf
```

**How interactive chat mode works:**
1. Displays all PDFs in `data/pdfs/` and already indexed documents (showing whether each file is indexed or not).
2. Select a PDF by number (or `0` for all indexed documents, or `P` to enter any PDF path). Unindexed PDFs are indexed automatically.
3. Ask questions directly at the `You >` prompt — answers, verbatim citations, and latency metrics are rendered automatically.
4. Built-in commands inside chat: `/switch` (change PDF), `/ingest` (index new PDFs), `/docs` (list indexed files), `/help`, and `/exit`.

#### Option B — REST API Server (FastAPI + Swagger UI)

If you prefer programmatic HTTP access or Swagger UI, run the FastAPI server:

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs (Swagger UI) will be available at `http://localhost:8000/docs`.

> **Note:** Qdrant local storage uses an exclusive file lock on `storage/qdrant`, so run either CLI Chat Mode or the Uvicorn server at a time.

---

## API Usage Examples

### 1. Health check (`GET /health`)

```bash
curl http://localhost:8000/health
```

### 2. Ingest PDFs (`POST /ingest`)

**Option A — Upload one or more PDF files:**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@data/pdfs/rfp_cloud_2026.pdf"
```

**Option B — Batch-ingest all PDFs inside `data/pdfs/`:**
```bash
curl -X POST http://localhost:8000/ingest
```

### 3. Query indexed documents (`POST /query`)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the administrative appeal deadline and the daily late penalty rate?",
    "doc_name": "rfp_cloud_2026.pdf"
  }'
```

#### Sample JSON Response (grounded answer found)

```json
{
  "answer": "Bidders have 3 business days to submit an administrative appeal, and unjustified delivery delays incur a late penalty of 0.5% per day calculated on the overdue portion.",
  "found_in_context": true,
  "confidence": "high",
  "citations": [
    {
      "document": "rfp_cloud_2026.pdf",
      "page": 14,
      "quote": "14.2. Following announcement of the winning bid, any bidder may file an administrative appeal within 3 (three) business days."
    },
    {
      "document": "rfp_cloud_2026.pdf",
      "page": 21,
      "quote": "21.3.1. A late delivery penalty of 0.5% (five-tenths of one percent) per day of unjustified delay shall apply to the overdue deliverable, capped at 30 days."
    }
  ],
  "retrieved_chunks_count": 5,
  "cache_hit": false,
  "latency": {
    "retrieval_ms": 28.45,
    "rerank_ms": 142.18,
    "generation_ms": 815.62,
    "total_ms": 986.25
  }
}
```

#### Sample JSON Response (explicit refusal — information not in context)

```json
{
  "answer": "The requested information was not found in the provided documents. I cannot answer reliably without explicit evidence in the retrieved context.",
  "found_in_context": false,
  "confidence": "low",
  "citations": [],
  "retrieved_chunks_count": 0,
  "cache_hit": false,
  "latency": {
    "retrieval_ms": 24.1,
    "rerank_ms": 118.4,
    "generation_ms": 0.0,
    "total_ms": 142.5
  }
}
```

---

## Testing, Linting & CI

All automated tests run locally in a few seconds without calling Gemini or downloading HuggingFace model weights (external dependencies are mocked). GitHub Actions runs the exact same checks on Python 3.11 and 3.12 on every push and pull request.

```bash
# Run the full test suite
pytest

# Run linter checks
ruff check src tests
```

---

## Engineering Trade-offs

### 1. Chunk Size & Overlap (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`)
- **Smaller chunks (300–400 chars):** sharpen dense vector focus for narrow lookups, but frequently split legal clauses away from their exceptions, sub-items, or caps, leading to partial answers and fragile quotes.
- **Larger chunks (1500–2000 chars):** preserve broader context, but dilute embedding precision, inflate LLM input token cost, and make pinpoint citations harder to verify.
- **Selected trade-off (`800 / 150` with hierarchical separators):** keeps complete paragraphs/sentences intact while ~19% overlap prevents losing rule boundaries across adjacent chunks.

### 2. Hybrid Search (Vector + BM25 + RRF) vs. Pure Vector Search
- **Pure Vector Search:** excels at semantic paraphrasing (*"late fee"* ↔ *"moratory penalty"*), but often underperforms on exact legal identifiers common in RFPs and contracts (e.g., `"Section 14.2"`, `"Law 14.133/2021"`, `"Annex III"`, specific acronyms).
- **Lexical Search (BM25 with accent-folding tokenization):** retrieves exact clauses, numbers, and multilingual terms in a few milliseconds.
- **Reciprocal Rank Fusion (`rrf_k=60`):** merges dense cosine scores and unbounded BM25 scores without brittle manual weight tuning, naturally boosting consensus chunks retrieved by both pipelines.

### 3. Cross-Encoder Reranker Impact
- **Bi-Encoders** embed queries and passages independently — fast across large corpora, but limited when fine-grained token interaction matters (negations such as *"except"*, *"does not apply"*, or closely related numeric thresholds).
- **Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`)** scores `(query, chunk)` jointly with full cross-attention, significantly improving Top-5 precision before generation.
- **Latency trade-off:** adds ~80–250 ms on CPU over the Top-15 RRF candidates, but reduces prompt tokens sent to Gemini, lowers hallucination risk, and enables a **pre-LLM relevance gate (`RERANK_SCORE_THRESHOLD`)** that short-circuits out-of-scope queries at zero LLM cost.

### 4. Persistent Query Cache with Document Invalidation
- Repeated questions over the same regulatory PDFs are common in legal/procurement workflows. Caching normalized queries on disk eliminates redundant retrieval, reranking, and LLM calls (`total_ms < 2ms`).
- Because regulations and contracts can be updated, re-ingesting a PDF automatically invalidates cached answers scoped to that document (and global `ALL` queries), preventing stale answers.

### 5. Production Roadmap
- **Containerization:** package the FastAPI service and dedicated Qdrant server via `Docker` / `docker-compose`.
- **Automated Evals:** build a golden Q&A evaluation set measuring `Recall@K`, `MRR`, citation faithfulness, and refusal accuracy (RAGAS / DeepEval) in CI.
- **OCR Fallback:** integrate OCR (e.g., Tesseract or Google Document AI) when `loader.py` detects image-only scanned PDF pages.
