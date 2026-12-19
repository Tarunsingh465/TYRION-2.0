# 🏭 TYRION-2.0 — Industrial Knowledge Intelligence & Decision Support System

> **A Practical Retrieval-Augmented Generation (RAG) System Engineered for Technical & Engineering Documentation**  
> **Author:** Tarun Singh — B.Tech Computer Science (Data Science & AI)  

[![Live App](https://img.shields.io/badge/Live%20Demo-tyrion--ai.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://tyrion-ai.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Serverless%20Vector%20DB-green.svg)](https://www.pinecone.io/)
[![Tests](https://img.shields.io/badge/Tests-158%20Passed%20(100%25)-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🌐 Live Deployment & Usage Notice

> **🚀 This project is LIVE and publicly accessible!**
> - **Live Web App (Frontend UI):** 👉 **[https://tyrion-ai.streamlit.app/](https://tyrion-ai.streamlit.app/)**
> - **Backend API (FastAPI on Render):** `https://tyrion-2-0.onrender.com` (`/health` endpoint)
>
> ### ⚠️ Fair-Use Warning — Free-Tier API Quotas
> All cloud AI services powering the live deployment (**Google Gemini Embeddings & Vision**, **NVIDIA NIM LLM**, and **Pinecone Serverless**) run on **free-tier API keys with strict rate and quota limits**.
> - **Please do not excessively use the live app** (avoid automated testing, repeated heavy document/image uploads, or spamming chat prompts), otherwise the free-tier API quota may run out and temporarily interrupt responses for everyone.
> - **Cold-Start Wakeup:** The backend runs on Render's free plan and sleeps after 15 minutes of inactivity. If the top-right indicator shows **`OFFLINE`**, click **🔄 Wake / Retry Backend** in the left sidebar and wait **30–60 seconds**.
> - **Private Per-Session Workspaces:** Each browser session is automatically isolated (`session_id` + secret token) so visitors cannot see, query, or delete another user's uploaded files, and uploaded documents auto-expire after **2 hours** of inactivity. Still, please avoid uploading sensitive or confidential files to the public demo.

---

## 1. Project Introduction

**TYRION-2.0** is an academic capstone and portfolio project designed to demonstrate a complete, modular, and defensible Retrieval-Augmented Generation (RAG) architecture.

### The Problem Being Solved
Standard LLM question-answering systems struggle with specialized technical, industrial, and compliance documents (such as ASME boiler codes, API standards, machinery operation manuals, and sensor troubleshooting guides). These documents feature:
- Dense technical jargon, acronyms, and alphanumeric part numbers.
- Structured tabular data and operational thresholds across sheets.
- Critical safety and precision requirements where hallucination cannot be tolerated.

### Intended Use Case & Capabilities
TYRION-2.0 serves as a local decision-support and knowledge-retrieval assistant for engineers and technical reviewers:
1. **Multi-format document & multimodal image ingestion:** Extracts structured text, sections, and tables from PDFs, Office documents (DOCX, PPTX), spreadsheets (Excel, CSV), Markdown/text notes, and standalone technical images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`, `.tif`).
2. **Multimodal vision & OCR intelligence:** Deep visual interpretation of P&ID diagrams, equipment nameplates, electrical schematics, chart trends, and scanned PDFs via Google Gemini Vision (`gemini-3.5-flash-lite` / `gemini-2.5-flash-lite`) with local OCR fallback (`pytesseract`).
3. **Hybrid semantic and keyword retrieval:** Combines high-dimensional dense vector embeddings with local Okapi BM25 sparse keyword matching via Reciprocal Rank Fusion (RRF).
4. **Similarity threshold gating & abstention:** Filters out low-confidence matches before calling the LLM, safely refusing to answer out-of-corpus queries with 0 citations.
5. **Evidence-grounded responses:** Synthesizes answers citing verified source files, page numbers, slide numbers, spreadsheet cells, and image indices.
6. **Empirical evaluation framework:** Ground-truth benchmarking across a 50-question industrial evaluation dataset with separated Development and Held-Out Test splits.

---

## 2. Key Features

- **Multi-Format & Multimodal Ingestion:** Extracts text from `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, and `.tif` files with clean structure preservation (e.g., Excel sheets converted to Markdown tables with retained column headers and cell coordinates).
- **Multimodal Image Understanding & OCR:** Direct ingestion of engineering diagrams, equipment nameplates, technical photos, and charts. Employs security preprocessors (magic byte header validation, decompression bomb safeguards, proportional aspect-ratio downscaling) and structured Pydantic schema contracts.
- **Scanned, Vector-Outlined PDF & Embedded Image Extraction:** Automatically detects scanned, image-only, or vector-outlined PDF pages (with zero extractable fonts or raster XObjects), extracts embedded images or renders the full page via PDFium (`pypdfium2`), and processes them through Gemini Vision or local Tesseract OCR. Also ingests embedded diagrams from DOCX, preserves slide numbers in PPTX, and captures worksheet names and cell anchor coordinates in XLSX.
- **Multi-Granularity Text Chunking:** Configurable character-bounded splitting (`small` = 500 chars, `medium` = 1000 chars, `large` = 1500 chars) assigning canonical, deterministic IDs (`{file_name}_{strategy}_{index}`) and preserving full multimodal provenance.
- **Google Gemini Embeddings:** Uses `models/gemini-embedding-001` (3072 dimensions) with verified local dimension caching, eliminating redundant network probe requests during server initialization.
- **Pinecone Dense Retrieval:** Cloud-managed serverless vector indexing with metadata filtering (`file_name`, `document_id`) and cosine distance metrics.
- **Local Okapi BM25 Sparse Search:** Pure Python lexical keyword retrieval running entirely in-memory on CPU in < 0.1 ms with JSON disk persistence.
- **Reciprocal Rank Fusion (RRF):** Merges dense semantic candidates and BM25 lexical candidates using rank-reciprocal scoring ($k=60$) to balance concept understanding with exact keyword matches.
- **Similarity-Gated Abstention, Tone Intelligence & Contextual Query Understanding:** Combines calibrated similarity thresholds ($\tau_{\text{dense}} = 0.65$, $\tau_{\text{bm25}} = 5.0$) with sub-millisecond query understanding for document-overview, indirect *"give me the whole detail"* / *"explain all topics"* synthesis, cross-page reading-order retrieval, history-aware referential follow-ups (*"is this relevant for research?"*), partial-caveat preservation, post-retrieval tone-aware conversational replies (acknowledging greetings, praise like *"Good Job"*, or calming user frustration after verifying it isn't in the uploaded document—at zero/minimal tokens), and prompt-injection guardrails while strictly rejecting off-domain trivia.
- **Multilingual Native-Language Q&A, Strict Hinglish Control & Anti-Hallucination Guardrail:** Supports queries in users' native languages (including Hindi/Devanagari, Tamil, Bengali, Spanish, French, German, Japanese, Arabic, etc.) by using Unicode-aware BM25 (`unicodedata` letter/number/combining-mark tokenization) plus cross-lingual English retrieval translation and generating answers **strictly in the user's matched language**. Answers in **English** for English queries (auto-switching cleanly back to English right after Hinglish turns), answers in **Romanized Hinglish** (Latin script only, zero Devanagari, English technical nouns intact) for both **natural Hinglish questions** (e.g., *"Toh kya isko hire kr sakte hai ?"*) and **explicit Hinglish requests** (`"in hinglish"`), and explains technical jargons on *"simple language"* requests. Also enforces an objective **Role-Specific Prerequisite Audit** (refusing to rubber-stamp mismatched candidates, e.g., Web Dev + LLM integration vs. statistics-driven Data Scientist) and triggers the deterministic **Tarun Guardrail** on unintelligible queries: `"Please use English — I'm not able to understand the query due to my guardrails defined by Tarun."`
- **Grounded LLM Generation:** Connects to cloud LLMs (NVIDIA NIM / OpenRouter) with strict system prompting enforcing evidence-grounded answers and explicit source citations.
- **Document Management & Persistent Metadata:** Full lifecycle API supporting multi-file upload, session-scoped document listing (`GET /api/v1/documents` returning active filenames alongside chunk counts, file/doc types, detected disciplines, and active chunking parameters), individual document deletion (synchronously clearing disk, Pinecone vectors, and BM25 index), and session workspace reset/wipe.
- **Seamless Chat-Bar Upload, Drag-and-Drop & `Ctrl+V` Image Paste:** Click the **`+`** icon inside the chat input bar, drag and drop **any** file onto the chat bar or single auto-indexing sidebar uploader (unsupported extensions or empty files are detected and flagged before calling the backend), or copy an image/screenshot (`Win+Shift+S` / **Copy Image**) and press **`Ctrl+V`** directly inside the text box—generic clipboard names are timestamp-renamed, auto-indexed into your session workspace, and answered immediately if you include a prompt.
- **Locked Chat Input Bar & Clean Sidebar:** The chat input box stays pinned at the bottom of the viewport while scrolling conversation history or sending queries, and the left sidebar consolidates upload into a single auto-indexing dropzone alongside persistent active chunking configuration (`strategy`, `chunk_size`, `chunk_overlap`) and per-document metadata cards.
- **Per-Session Isolation, Audit Telemetry & Security Hardening:** Automatically isolates every visitor's uploads, BM25 index, and Pinecone vectors by cryptographic `session_id` + SHA-256-hashed `session_token` with automatic TTL expiration (`SESSION_TTL_MINUTES`), records visitor IP/device timestamps, uploaded filenames/metadata, and queries in **Supabase PostgreSQL** (cloud) or **MySQL 8.0** (local PC), and hardens endpoints with optional `BACKEND_API_KEY` verification, sliding-window rate limiting, path-traversal/upload-size checks, XSS-escaped source cards, and security HTTP headers.
- **Live Unified Evaluation Dashboard:** Interactive Streamlit evaluation tab visualizing the freshly executed IR calibration, Dev/Test retrieval metrics, chunk sensitivity, latency breakdown, full 36-check V2 feature suite (PDFium/NIM-VL failover, query understanding, tone intelligence, security guardrails, UI contracts), audited qualitative pilot answers & citations, and downloadable [RAG_EVALUATION_REPORT.md](RAG_EVALUATION_REPORT.md).

---

## 3. System Architecture & Communication Flow

The system separates concerns across three primary layers: presentation (Streamlit), API/orchestration (FastAPI), and storage/retrieval (Pinecone + local BM25).

```mermaid
flowchart TD
    subgraph UI ["🖥️ Presentation Layer"]
        Streamlit["Streamlit Web Interface\n(frontend/app.py)"]
    end

    subgraph API ["⚡ API & Orchestration Layer (FastAPI)"]
        FastAPI["FastAPI REST Endpoints\n(app/main.py, app/api/routes.py)"]
        Supervisor["Supervisor & Intent Router\n(app/services/supervisor_service.py)"]
        RelevanceFilter{"Similarity Gating\n(τ_dense >= 0.65, τ_bm25 >= 5.0)"}
    end

    subgraph INGEST ["📥 Ingestion Pipeline (app/ingestion)"]
        DocLoader["Multi-Format Document Loader\n(PDF, DOCX, PPTX, XLSX, CSV, MD, TXT)"]
        Splitter["DocumentSplitter\n(Small: 500, Medium: 1000, Large: 1500)"]
        GeminiEmbed["Google Gemini Embeddings\n(models/gemini-embedding-001, 3072d)"]
    end

    subgraph STORAGE ["💾 Storage & Indexing Layer"]
        PineconeIndex[("🌲 Pinecone Vector DB\n(Serverless, Cosine Similarity)")]
        BM25Store[("📄 Local BM25 Index\n(CPU In-Memory, JSON Persisted)")]
    end

    subgraph RETRIEVAL ["🔍 Hybrid Retrieval Engine (app/retrieval)"]
        DenseRetriever["Dense Semantic Retrieval\n(PineconeManager)"]
        BM25Retriever["Sparse Lexical Retrieval\n(BM25Index)"]
        RRF["Reciprocal Rank Fusion\n(RRF Score: Σ 1 / (60 + rank))"]
    end

    subgraph LLM ["🤖 LLM Generation Layer (app/llm)"]
        ContextAssembler["Context & History Assembler\n(Top-K Chunks + Metadata)"]
        LLMInference["LLM Client\n(NVIDIA NIM / OpenRouter)"]
        GroundedAnswer["Grounded Response\n(Markdown Answer + Source Citations)"]
    end

    %% Ingestion Flow
    Streamlit -->|"POST /api/v1/upload"| FastAPI
    FastAPI --> DocLoader
    DocLoader --> Splitter
    Splitter --> GeminiEmbed
    Splitter --> BM25Store
    GeminiEmbed --> PineconeIndex

    %% Query Flow
    Streamlit -->|"POST /api/v1/chat"| FastAPI
    FastAPI --> Supervisor
    Supervisor -->|"Route: RAG"| RelevanceFilter
    RelevanceFilter -->|"Passes Cutoff"| DenseRetriever
    RelevanceFilter -->|"Passes Cutoff"| BM25Retriever
    RelevanceFilter -->|"Below Cutoff (Abstain)"| Streamlit

    DenseRetriever <--> PineconeIndex
    BM25Retriever <--> BM25Store

    DenseRetriever --> RRF
    BM25Retriever --> RRF
    RRF --> ContextAssembler
    ContextAssembler --> LLMInference
    LLMInference --> GroundedAnswer
    GroundedAnswer --> Streamlit

    %% Document Management Flow
    Streamlit -->|"GET /api/v1/documents<br/>DELETE /api/v1/documents/{name}"| FastAPI
```

---

## 4. Technology Stack

| Layer / Role | Technology | Implementation Detail & Rationale |
|:---|:---|:---|
| **API Framework** | **FastAPI** + **Uvicorn** | Asynchronous HTTP REST endpoints with automatic OpenAPI documentation and Pydantic schema validation. |
| **Web Frontend** | **Streamlit** | Interactive UI hosted at **[tyrion-ai.streamlit.app](https://tyrion-ai.streamlit.app/)** with a dual-tab layout (Interactive Chat vs. Benchmark Dashboard), locked bottom chat bar, `+` / drag-and-drop / `Ctrl+V` image paste upload, and persistent sidebar document/chunking metadata. |
| **Vector Database** | **Pinecone Serverless** | Cloud-managed vector database operating on AWS (`us-east-1`) with cosine similarity; removes local RAM load. |
| **Sparse Retrieval** | **Okapi BM25** | Custom Python BM25 implementation running on CPU with sub-millisecond retrieval (0.08 ms) and JSON persistence. |
| **Embedding Model** | **Google Gemini** | `models/gemini-embedding-001` (3072 dimensions) accessed via Google AI Studio API. |
| **LLM Inference** | **NVIDIA NIM** / **OpenRouter** | Cloud inference using Nemotron / Llama-3.3 models via OpenAI-compatible endpoints; avoids requiring local GPU hardware. |
| **Vision & OCR** | **Gemini Vision / NIM VL / Tesseract** | `gemini-3.5-flash-lite` structured schema extraction with automatic **NVIDIA NIM Vision-Language (`-vl-`)** failover on `RECITATION`/rate-limit blocks, local fallback via `pytesseract`, Pillow preprocessing, and centralized quota management. |
| **Document Parsers** | `pypdf`, `pypdfium2`, `python-docx`, `python-pptx`, `pandas`, `openpyxl`, `tabulate`, `Pillow`, `pytesseract` | Format-specific local extraction, full-page PDFium rendering for vector-outlined/image PDFs, and Gemini Vision / Tesseract OCR for scanned pages, technical images, and embedded diagrams. |
| **Quota & Cache Engine** | Two-Tier Persistent Disk & Memory Cache | SHA-256 byte caching for vision findings & text embeddings; daily call ceilings, per-upload limits, and exponential jitter backoff on 429 errors. |
| **Session Isolation & Audit DB** | **SQLAlchemy** (**Supabase Postgres** / **MySQL 8.0** / SQLite) | Isolates per-browser storage/BM25/Pinecone via `session_id` + `session_token` with TTL auto-cleanup while logging session IP/visit times, document metadata, and query audit trails. |
| **Test Suite** | Python **`unittest`** | 158 unit, integration, multimodal vision, quota protection, query understanding, resume prerequisite auditing, multilingual/Unicode BM25 & Tarun guardrail, conversational tone, security/isolation, evaluation suite, and frontend tests achieving 100% pass rate. |

---

## 5. End-to-End RAG Pipeline Workflow

```
[1. Document Upload]  ──► User uploads files via Streamlit or POST /api/v1/upload
         │
[2. Text Extraction]  ──► Format-specific parser extracts text, tables, and page metadata
         │
[3. Text Chunking]    ──► DocumentSplitter creates character chunks with canonical IDs
         │
[4. Dual Indexing]    ──► Dense: Chunks embedded via Gemini (3072d) and upserted to Pinecone
                      ──► Sparse: Tokenized terms indexed into local BM25 index
         │
[5. Query Processing] ──► User submits question; Supervisor classifies route (Greeting vs. RAG)
         │
[6. Relevance Gating] ──► Checks whether top scores satisfy similarity thresholds (τ_dense, τ_bm25)
         │
[7. Hybrid Retrieval] ──► Queries both Pinecone and BM25; merges ranks via Reciprocal Rank Fusion
         │
[8. Context Assembly] ──► Formats top-k chunks into structured context with conversation history
         │
[9. LLM Generation]   ──► RAGChain calls cloud LLM with grounded system instructions
         │
[10. Cited Response]  ──► Returns Markdown response accompanied by structured source citations
```

---

## 6. Retrieval Strategy: Dense, Sparse & Hybrid Fusion

### Why Hybrid Retrieval?
Dense vector embeddings capture deep semantic meaning and conceptual synonyms (e.g., understanding that *"elevated temperature"* relates to *"thermal overheating"*). However, dense retrieval can struggle with exact technical alphanumeric codes, standard designations (e.g., *"ASME Section VIII Div 1"*), and specific tag identifiers (e.g., *"API 610"*).

Conversely, BM25 excels at exact keyword matching but cannot capture paraphrased concepts. Combining both through **Reciprocal Rank Fusion (RRF)** provides balanced retrieval:

1. **Dense Retrieval:** Retrieves candidates from Pinecone based on cosine similarity ($\ge 0.65$).
2. **Sparse Retrieval:** Retrieves candidates from the local BM25 index based on Okapi term weighting ($\ge 5.0$).
3. **Reciprocal Rank Fusion:** Evaluates the relative ranks of candidates across both candidate pools using:
   $$\text{RRF Score}(d) = \sum_{m \in \{\text{dense}, \text{bm25}\}} \frac{1}{60 + r_m(d)}$$
   where $r_m(d)$ is the 1-based rank of document $d$ in retrieval method $m$.
4. **Similarity Filtering:** If candidates fail both dense and sparse score thresholds, the system immediately abstains from answering, avoiding hallucinations and saving LLM inference tokens.

---

## 7. Experimental Evaluation & Benchmark Results

The retrieval and generation quality of TYRION-2.0 was experimentally evaluated against a dedicated benchmark dataset:
- **Corpus:** 10 authentic industrial specifications (centrifugal pumps, marine turbochargers, steam boilers, gas turbines, transformers, chillers, pressure vessels).
- **Benchmark Questions:** 50 curated technical questions annotated with ground-truth chunk provenance and answerability labels.
- **Split Isolation:** 35 Development queries (used for threshold calibration and parameter selection) and 15 Held-Out Test queries (unseen validation).

### Benchmark Results (Held-Out Test Split, $N=15$)

*Evaluated with frozen calibrated thresholds: $\tau_{\text{dense}} = 0.65$, $\tau_{\text{bm25}} = 5.0$, $K=5$, $RRF\ k=60$.*

| Retrieval Pipeline | Hit Rate@5 [95% CI] | Recall@5 [95% CI] | Precision@5 [95% CI] | MRR [95% CI] | Correct Abstention Rate (CAR) | Mean Latency |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Dense Semantic (Pinecone)** | **0.9091** [0.73, 1.0] | **0.9091** [0.73, 1.0] | 0.1818 [0.15, 0.20] | **0.9091** [0.73, 1.0] | **100.0% (4/4)** | 861.98 ms |
| **Sparse Lexical (Okapi BM25)** | 0.8182 [0.55, 1.0] | 0.8182 [0.55, 1.0] | 0.1636 [0.11, 0.20] | 0.8182 [0.55, 1.0] | **100.0% (4/4)** | **0.08 ms** |
| **Hybrid RRF (Dense + BM25)** | **0.9091** [0.73, 1.0] | **0.9091** [0.73, 1.0] | 0.1818 [0.15, 0.20] | **0.9091** [0.73, 1.0] | **100.0% (4/4)** | 862.31 ms |

> *Precision@5 Clarification:* In this evaluation benchmark, each answerable query is mapped to exactly 1 primary ground-truth target chunk. Retrieving $K=5$ chunks yields a mathematical maximum precision of $1/5 = 0.2000$.

### Latency Decomposition Profile
- **Local BM25 Lookup:** **0.08 ms** (pure CPU memory lookup).
- **Cloud Embedding Generation:** **689.58 ms** (Google Gemini API network round-trip).
- **Pinecone Vector Search:** **172.40 ms** (Serverless vector search round-trip).
- **RRF Rank Fusion:** **0.30 ms** (in-memory candidate scoring).
- **Total Hybrid Retrieval:** **862.36 ms** (dominated by cloud network latency).

### Qualitative Answer Generation Assessment (Pilot Sample)
A human-reviewed pilot audit was conducted across 6 representative industrial questions (factual lookup, calculation, troubleshooting, comparison, and out-of-domain abstention):
- **Faithfulness:** 5/6 (83.3%) — 5 questions demonstrated exact verbatim alignment; audited review uncovered 1 factual numerical error in EVAL-023 (tube-side pressure drop reported as 0.85 bar vs true 0.45 bar).
- **Answer Relevance:** 6/6 (100.0%) (directly addressed the query requirements).
- **Citation Validity:** 5/6 (83.3%) (5 valid citations; EVAL-023 cited non-existent sheet name).
- **Abstention Safety:** Out-of-corpus queries (e.g., quantum computing questions) triggered correct rejection with zero source citations.
- *Disclosure:* Generation quality was assessed via this 6-question qualitative diagnostic sample; it does not claim to be a large-scale statistical benchmark.

---

## 8. Installation & Setup Guide

### System Requirements
- Windows 10/11, macOS, or Linux.
- Python 3.11 or higher.
- 8 GB RAM (runs comfortably on CPU).
- Internet connection (for cloud embedding and LLM APIs).

### Step 1: Clone the Repository
```powershell
git clone https://github.com/Tarunsingh465/TYRION-2.0.git
cd TYRION-2.0
```

### Step 2: Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate          # On Windows
# source .venv/bin/activate       # On Linux/macOS
```

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables
Copy the template to create your `.env` file:
```powershell
copy .env.example .env            # On Windows
# cp .env.example .env            # On Linux/macOS
```

Edit `.env` with your API credentials:
```ini
# Primary LLM Provider: NVIDIA NIM (Free tier at https://build.nvidia.com)
NVIDIA_API_KEY=nvapi-your-nvidia-api-key

# Vector DB & Embeddings:
GOOGLE_API_KEY=your-google-api-key       # Free from Google AI Studio
PINECONE_API_KEY=your-pinecone-api-key   # Free Serverless tier from Pinecone

# Pinecone Index Settings:
PINECONE_INDEX_NAME=tyrion-2-0
PINECONE_NAMESPACE=default

# Model Settings:
LLM_MODEL=meta/llama-3.3-70b-instruct
EMBEDDING_MODEL=models/gemini-embedding-001
EMBEDDING_DIMENSION=3072

# Retrieval & Chunking:
TOP_K=5
RAG_SIMILARITY_THRESHOLD=0.65
BM25_SIMILARITY_THRESHOLD=5.0
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Session Isolation, Database & Security Hardening:
# Cloud (Supabase Session Pooler - IPv4 compatible for Render):
# DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require
# Local PC (MySQL): mysql+pymysql://root:<password>@localhost:3306/tyrion_db
# Leave blank for automatic local SQLite fallback (data/tyrion_local.db)
DATABASE_URL=
SESSION_TTL_MINUTES=120
BACKEND_API_KEY=
ADMIN_API_KEY=
ALLOWED_ORIGINS=*
RATE_LIMIT_REQUESTS_PER_MINUTE=60
MAX_FILES_PER_UPLOAD=10
MAX_ACTIVE_DOCS_PER_SESSION=25
HIDE_API_DOCS=false
```

### Step 5: Start the FastAPI Backend
```powershell
python run.py
```
- API will start at: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Step 6: Start the Streamlit Frontend
In a separate terminal window:
```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```
- Web UI will launch at: `http://localhost:8501`

### Step 7: Run the Automated Test Suite
Execute all 158 tests to verify full pipeline, isolation, security, resume prerequisite auditing, multilingual/guardrail behavior, evaluation suite, and frontend UX integrity:
```powershell
python -m unittest discover -s tests -v
```

### Cloud Deployment (Free Tier)
This repository is pre-configured for zero-cost cloud hosting via:
- **Live Frontend UI (Streamlit Community Cloud):** **[https://tyrion-ai.streamlit.app/](https://tyrion-ai.streamlit.app/)** — runs `frontend/app.py` (Python `3.11`) with `BACKEND_URL` and matching `BACKEND_API_KEY` configured in Streamlit Secrets.
- **Backend API (Render):** `https://tyrion-2-0.onrender.com` — deployed via [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) (FastAPI + Uvicorn + Linux `tesseract-ocr`). Set `DATABASE_URL` (Supabase Postgres), `BACKEND_API_KEY`, and your AI API keys in Render Environment Variables (`HIDE_API_DOCS=true` and `ALLOWED_ORIGINS=https://tyrion-ai.streamlit.app` are pre-configured).
See [`DOCUMENTATION.md`](DOCUMENTATION.md) for detailed deployment instructions.

---

## 🔒 Security, Multi-Tenant Session Isolation & Audit Logging

To prevent cross-user data leakage on shared deployments while remaining zero-friction for visitors:

### 1. Strict Per-Session Workspace Isolation
- When a visitor opens the app, the frontend silently creates an isolated session via `POST /api/v1/session/start`, receiving a random `session_id` and high-entropy `session_token` (stored in the database only as a **SHA-256 hash** and verified via `hmac.compare_digest`).
- All document endpoints (`/upload`, `/documents`, `/documents/{name}`, `/chat`) require `X-Session-ID` and `X-Session-Token` headers.
- **Disk:** Files are saved exclusively inside `data/uploads/{session_id}/` with path-traversal protection.
- **BM25:** Each session uses its own sparse index (`data/bm25/{session_id}.json`) via `BM25Manager`.
- **Pinecone:** Chunks use session-prefixed IDs (`{session_id}_{file_name}_{strategy}_{index}`) and attach `session_id` + `expires_at` metadata. Every query and delete enforces `{"session_id": {"$eq": session_id}}`, avoiding Pinecone Starter's 100-namespace limit while preventing filename collisions across visitors.
- **Automatic TTL Expiration:** Idle sessions expire after `SESSION_TTL_MINUTES` (default `120` minutes). A background/lazy sweep automatically deletes expired upload folders, BM25 indexes, and Pinecone vectors.

### 2. Extra Security Hardening
- **Backend Gateway Key (`BACKEND_API_KEY`):** Optional shared `X-Backend-Key` header between Streamlit Cloud Secrets and Render blocks unauthorized direct API calls to your backend.
- **Rate Limiting:** Thread-safe sliding-window per-IP rate limiting (`RATE_LIMIT_REQUESTS_PER_MINUTE`) returns HTTP `429` on bursts.
- **Upload Guardrails:** Enforces `MAX_FILE_SIZE_MB` (20 MB, HTTP `413`), non-empty checks, `MAX_FILES_PER_UPLOAD`, and `MAX_ACTIVE_DOCS_PER_SESSION`.
- **XSS & HTTP Header Hardening:** Escapes rendered filenames and citation metadata in the Streamlit UI (`html.escape`) and attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on API responses.
- **Production API Docs Lock:** Set `HIDE_API_DOCS=true` (enabled in [`render.yaml`](render.yaml)) to disable `/docs`, `/redoc`, and `/openapi.json` in production.

### 3. Audit Database & Owner CLI (`app/db/manage_sessions.py`)
Session activity is persisted in 3 lightweight SQLAlchemy tables (`rag_sessions`, `document_logs`, `query_logs` — storing visitor IP, `User-Agent`, timezone, timestamps, uploaded **filenames/metadata only**, and questions asked):
- **Production:** Connect **Supabase PostgreSQL** via `DATABASE_URL` in Render.
- **Local PC:** Connect **MySQL 8.0** via `DATABASE_URL=mysql+pymysql://...` in `.env` (falls back to `data/tyrion_local.db` SQLite if unset).

Inspect, delete, or wipe Pinecone vectors directly from your codebase:
```powershell
python -m app.db.manage_sessions list                 # List sessions, IPs, visit times & counts
python -m app.db.manage_sessions inspect <session_id> # View uploaded document names & questions asked
python -m app.db.manage_sessions delete <session_id>  # Wipe DB logs, local files, BM25 & Pinecone vectors
python -m app.db.manage_sessions cleanup              # Immediately purge expired sessions' storage
python -m app.db.manage_sessions pinecone-stats       # Show total indexed vectors & namespaces in Pinecone
python -m app.db.manage_sessions wipe-pinecone        # Admin: wipe ALL indexed vectors from Pinecone (syncs local storage)
```
*(Optional remote wipe API: if `ADMIN_API_KEY` is configured in Render, `GET /api/v1/admin/pinecone/stats` and `DELETE /api/v1/admin/pinecone` with header `X-Admin-Key` allow triggering a full Pinecone wipe remotely; when `ADMIN_API_KEY` is blank, both endpoints stay disabled with HTTP `403`.)*

---

## 9. Usage Guide & Demonstration Scenarios

> **Live Demo:** Access the deployed app directly at **[https://tyrion-ai.streamlit.app/](https://tyrion-ai.streamlit.app/)** (or run locally at `http://localhost:8501`).

### Workflow 1: Document Upload, Clipboard Paste & Drag-and-Drop Indexing
1. Open the Streamlit interface at **[https://tyrion-ai.streamlit.app/](https://tyrion-ai.streamlit.app/)** (or `http://localhost:8501` locally).
2. Upload files or images in **either** of two ways:
   - **Chat Input Bar (Fastest, Fixed at Bottom):**
     - Click the **`+`** icon inside the chat box to pick one or more files.
     - **Drag and drop any file** onto the chat input bar—unsupported extensions or empty files are immediately detected and flagged client-side, while valid files (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif`) auto-index.
     - Copy an image or screenshot (`Win+Shift+S` / **Copy Image**) and press **`Ctrl+V`** directly inside the chat text box. Generic clipboard names (`image.png`, `image.jpg`, `image.jpeg`, `image.webp`) are automatically given unique timestamped names (`pasted_image_YYYYMMDD_HHMMSS_N.ext`) and indexed immediately—optionally answering a question you type in the same message.
   - **Left Sidebar (`Upload & Ingest`):** Drag-and-drop or browse files in the single auto-indexing uploader (no extra Upload button needed).
3. As you scroll through long answers or submit follow-up prompts, the chat input box remains fixed in place at the bottom of the screen.
4. Uploaded files persist across reruns in the left sidebar under **Knowledge Base Documents**, displaying active **chunking settings** (`strategy`, `chunk_size`, `chunk_overlap`), latest upload summary, and per-document metadata (**chunk count**, **file/doc type**, **detected discipline**) alongside individual 🗑 delete buttons.

### Workflow 2: Asking Questions with Grounded Citations
1. In the chat input, ask a specific technical question (e.g., *"What is the minimum shell thickness formula under ASME Section VIII?"*).
2. The system executes hybrid retrieval, presents the answer in structured Markdown, and attaches source cards showing:
   - File name (e.g., `pressure_vessel_asme_sec_viii.md`)
   - Page number (e.g., `Page 1`)
   - Section heading (e.g., `Maximum Allowable Working Pressure`)

### Workflow 3: Out-of-Domain Abstention
1. Ask a question unrelated to the uploaded documentation (e.g., *"Who was Napoleon Bonaparte?"*).
2. The relevance gating check detects that cosine similarity is below the threshold ($\tau = 0.65$) and BM25 score is below $5.0$.
3. The system returns an **Out-of-Domain Request** notice without calling the LLM and without displaying citations.

### Workflow 4: Document Deletion
1. In the sidebar under **Knowledge Base Documents**, click the 🗑 button next to any document.
2. The backend deletes the file from local storage, purges its vectors from Pinecone, and removes its entries from the BM25 index.

### Workflow 5: Benchmark Dashboard
1. Switch to the **Evaluation & Benchmark Dashboard** tab in the web interface.
2. View live metrics for Development and Held-Out Test splits, threshold calibration curves, chunk size sensitivity, latency decompositions, and qualitative answer audits.

---

## 10. Demonstration Checklist

To demonstrate the application during an evaluation or interview, follow this checklist:

| Step | Action | Expected Demonstration Behavior |
|:---:|:---|:---|
| **1** | **Application Launch** | Backend starts on port 8000; frontend opens on port 8501 with status indicator showing `ONLINE` (green). |
| **2** | **Document Upload** | Upload an industrial specification (e.g., `marine_diesel_turbocharger_manual.md`). Ingestion completes and file appears in sidebar list. |
| **3** | **Technical Retrieval Query** | Ask: *"What is the nominal compressor pressure ratio of the turbocharger?"* → System retrieves manual and answers *"3.8:1 with max rotor speed 18,500 RPM"* with source citation. |
| **4** | **Engineering Problem-Solving** | Ask: *"Why is my 4-20mA loop saturating above 20.8 mA?"* → System identifies ground loop interference and cites troubleshooting guide. |
| **5** | **Abstention Verification** | Ask: *"What is the quantum superposition decoherence time?"* → System safely abstains stating documentation does not cover quantum physics (0 citations). |
| **6** | **Document Deletion** | Click 🗑 next to the uploaded document → Document is removed from sidebar and vector database; subsequent queries abstain. |
| **7** | **Evaluation Review** | Switch to the Evaluation tab → Walk through the 50-question benchmark, split design, and latency comparison (BM25 0.08 ms vs. Dense 861.9 ms). |

---

## 11. Known Limitations

1. **Cloud Embedding Latency:** Dense vector retrieval requires an external API call to Google Generative AI (~689 ms network latency), which dominates overall retrieval time compared to local BM25 (0.08 ms).
2. **In-Memory BM25 Scale:** The BM25 index is maintained in-memory with JSON disk persistence. This is efficient for small-to-medium collections (< 10,000 chunks) but would require a disk-backed inverted index engine (such as Tantivy or Lucene) for enterprise-scale corpora.
3. **Session-Based Chat History:** Chat history is stored in Streamlit session state and is cleared when the browser tab is refreshed, rather than persisting in an external database.
4. **Evaluation Dataset Size:** The quantitative benchmark is based on 50 curated technical questions across 10 documents; while sufficient for capstone validation and threshold calibration, it is not an exhaustive multi-thousand query enterprise benchmark.
5. **External API Dependency:** Cloud inference (NVIDIA NIM / OpenRouter) and embeddings (Google Gemini) require an active internet connection and valid API credentials.

---

## 12. Realistic Future Improvements

- **Cross-Encoder Re-Ranking:** Implement a secondary re-ranking stage using a lightweight cross-encoder (e.g., `BAAI/bge-reranker-base`) to score top RRF candidates before LLM synthesis.
- **Persistent Chat History:** Persist conversation threads and feedback in an SQLite or PostgreSQL database with session tokens.
- **Quantized Local Embeddings:** Add an optional local embedding fallback (e.g., ONNX-quantized `all-MiniLM-L6-v2`) for completely offline execution.
- **OCR Table Boundary Detection:** Enhance scanned document parsing with specialized table-structure recognition models.

---

## 📄 License & Attribution

- **Project:** TYRION-2.0 (Industrial Knowledge Intelligence & Decision Support System)
- **Developer:** Tarun Singh — B.Tech Computer Science (Data Science & AI)
- **License:** [MIT License](LICENSE)
