# Regulation RAG Assistant

[![CI](https://github.com/brenonishimoto/regulation-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/brenonishimoto/regulation-rag-assistant/actions/workflows/ci.yml)

🇺🇸 **English** | [🇧🇷 Português (BR)](README.pt-BR.md)

Production-oriented assistant for analyzing **RFPs, regulations, and legal contracts in PDF** using **Hybrid RAG (Dense Vector + BM25 via Reciprocal Rank Fusion)**, **Cross-Encoder Reranking**, and **Zero-Hallucination Structured Citations** powered by **Gemini 3.8 Flash**.

Every factual claim must be backed by explicit provenance containing the **document filename**, **page number**, and **verbatim quote**. When the requested information is missing from the indexed documents, the system explicitly refuses to answer (`found_in_context: false`, `citations: []`).

---

## Architecture

### Mermaid Diagram

```mermaid
flowchart LR
    subgraph Ingest ["1. Ingestion Pipeline (POST /ingest)"]
        PDF["PDFs (data/pdfs or upload)"] --> Loader["PyMuPDF Loader\n(page-by-page)"]
        Loader --> Chunker["TextChunker\n(overlap + UUIDv5)"]
        Chunker --> E5Doc["multilingual-e5-small\n('passage: ')"]
        E5Doc --> Qdrant[("Qdrant Local\n(storage/qdrant)")]
        Chunker --> BM25[("BM25 JSON Index\n(storage/bm25_index.json)")]
    end

    subgraph Query ["2. Query Pipeline (POST /query)"]
        Q["Question + optional filter (doc_name)"] --> E5Q["multilingual-e5-small\n('query: ')"]
        E5Q --> Vec["Vector Search\n(Qdrant Top-K)"]
        Q --> Lex["Lexical Search\n(BM25 Top-K)"]
        Vec --> RRF["Reciprocal Rank Fusion\n(RRF)"]
        Lex --> RRF
        RRF --> Rerank["Cross-Encoder Reranker\n(mmarco-mMiniLMv2)"]
        Rerank --> Gate{"Passes threshold?"}
        Gate -- "No" --> Refuse["Pre-LLM Explicit Refusal\n(zero generation cost)"]
        Gate -- "Yes" --> Gemini["Gemini 3.8 Flash\n(Structured Output JSON)"]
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
              Gemini 3.8 Flash (temperature=0.0, response_schema=RAGResponse)
                                           v
           Citation Verification (document, page, quote) -> Strict JSON Response
```

---

## Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Modular, strongly typed codebase without heavy orchestration frameworks |
| **PDF Extraction** | `pymupdf` | Page-by-page text extraction preserving `doc_name` and `page_number` |
| **Embeddings (Multilingual)** | `intfloat/multilingual-e5-small` | Dense semantic embeddings with asymmetric `passage:` / `query:` prefixes |
| **Vector Search** | `qdrant-client` (local on disk) | Vector similarity search with exact `doc_name` payload filtering |
| **Lexical Search** | `rank-bm25` | Exact keyword matching for section numbers, statutes, acronyms, and clauses |
| **Rank Fusion** | Reciprocal Rank Fusion (RRF) | Scale-invariant fusion of dense and lexical rankings |
| **Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Pairwise `(query, passage)` neural reranking with relevance cutoff |
| **LLM + Structured Output** | `google-genai` (`gemini-3.8-flash`) + `pydantic` | Strict JSON output (`response_schema`) enforcing mandatory citations |
| **API** | `fastapi` + `uvicorn` | `/health`, `/ingest`, and `/query` endpoints with per-stage latency telemetry |
| **Quality & Testing** | `pytest`, `httpx`, `ruff` | Unit tests, mocked API integration tests, and linting |

---

## Project Structure

```text
regulation-rag-assistant/
├── .env.example                 # Environment variable template (no secrets)
├── .gitignore                   # Ignores .env, data/, storage/, venvs, and caches
├── pyproject.toml               # Pytest and Ruff configuration
├── requirements.txt             # Python dependencies
├── README.md                    # Main documentation (English)
├── README.pt-BR.md              # Portuguese documentation (PT-BR)
├── data/
│   └── pdfs/                    # Local test PDFs (gitignored)
├── storage/                     # Local Qdrant and BM25 indexes (gitignored)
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
│   │   └── rag_chain.py         # Grounded prompt, Gemini structured output, and guardrails
│   ├── api/
│   │   └── main.py              # FastAPI app (/health, /ingest, /query)
│   └── cli.py                   # Interactive CLI chat mode (`python -m src.cli start`)
└── tests/
    ├── test_chunker.py          # Chunker, overlap, and metadata unit tests
    ├── test_hybrid_search.py    # BM25, RRF, document filter, and reranker unit tests
    ├── test_schemas.py          # Pydantic validation and anti-hallucination guardrail tests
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

If you prefer programmatic HTTP access or Swagger UI, keep using the FastAPI server:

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
  "latency": {
    "retrieval_ms": 24.1,
    "rerank_ms": 118.4,
    "generation_ms": 0.0,
    "total_ms": 142.5
  }
}
```

---

## Testing & Code Quality

All automated tests run locally without calling Gemini or downloading HuggingFace model weights:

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

### 4. Production Roadmap
- **Containerization:** package the FastAPI service and dedicated Qdrant server via `Docker` / `docker-compose`.
- **Automated Evals:** build a golden Q&A evaluation set measuring `Recall@K`, `MRR`, citation faithfulness, and refusal accuracy (RAGAS / DeepEval) in CI.
- **OCR Fallback:** integrate OCR (e.g., Tesseract or Google Document AI) when `loader.py` detects image-only scanned PDF pages.
