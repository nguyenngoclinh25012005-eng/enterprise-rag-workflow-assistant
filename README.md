# Enterprise RAG Chatbot & Workflow Automation Assistant

A lightweight, modular **Business AI Chatbot** combining **Retrieval-Augmented Generation (RAG)** over internal Standard Operating Procedures (SOPs) with **AI-driven Process Automation** backed by SQLite.

Built with clean Object-Oriented Python and zero heavy external dependencies so every mathematical and architectural component—from TF-IDF vector normalization and Cosine Similarity search to workflow intent routing and REST API serving—is transparent, testable, and easy to extend.

---

## Key Capabilities

1. **Retrieval-Augmented Generation (RAG) over Internal SOPs**
   - Context-aware Markdown section chunking (`knowledge_base/*.md`) preserving document and heading metadata.
   - Smoothed **TF-IDF vectorization** (unigrams + bigrams) with $L_2$ normalization and **Cosine Similarity** retrieval:
     $$\text{tf}(t, d) = 1 + \ln(\text{count}(t, d)), \quad \text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1, \quad \text{sim}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \|\mathbf{d}\|_2}$$
   - Returns source citations (`doc_name`, `section_title`, similarity score) alongside every answer to prevent hallucinations.

2. **AI-Driven Business Process Automation (SQLite)**
   - Detects actionable operational intents from natural-language chat and persists structured records into `SQLite`:
     - **HR Leave Request Automation (`CREATE_LEAVE_REQUEST`):** Extracts leave duration, start date, leave type (`Annual` vs. `Sick`), validates compliance against `hr_leave_policy.md` (advance notice & medical certificate rules), and creates a `leave_requests` record.
     - **IT Support Ticket Automation (`CREATE_SUPPORT_TICKET`):** Classifies incident priority (`High` / `Medium` / `Low`), assigns response SLAs grounded in `it_security_sop.md`, and logs a `support_tickets` record.

3. **Dual-Mode Generation (Cloud Gemini LLM + Offline Fallback)**
   - **Zero-Key Offline Mode:** Works immediately out-of-the-box via sentence-level extractive ranking over top-$k$ RAG chunks.
   - **Gemini LLM Mode:** Set `GEMINI_API_KEY` in `.env` to synthesize responses with `gemini-2.5-flash` strictly grounded in retrieved chunks.

---

## Project Architecture

```text
enterprise-rag-workflow-assistant/
├── app.py                        # HTTP REST API + Web UI server & CLI entry point
├── knowledge_base/               # Internal company SOP documents (.md)
│   ├── hr_leave_policy.md
│   ├── it_security_sop.md
│   └── engineering_workflow_sop.md
├── src/
│   ├── rag_engine.py             # Markdown chunker + TF-IDF Cosine Similarity retriever
│   ├── workflow_db.py            # SQLite persistence layer for HR & IT workflows
│   └── assistant.py              # Intent router, SOP policy validator & Gemini/Extractive generator
├── static/
│   └── index.html                # Interactive 2-column Chat & Live Workflow Monitor UI
└── tests/
    └── test_assistant.py         # Unit tests for RAG accuracy & SQLite workflow execution
```

---

## Quickstart

### 1. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```
*(On Windows with Python Launcher, use `py` instead of `python`)*

### 2. Launch Web Chat UI & REST API
```bash
python app.py
```
Open **http://127.0.0.1:8000** in your browser.

### 3. Optional: Enable Google Gemini LLM
```bash
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY
python app.py
```

### 4. Run in Terminal CLI Mode
```bash
python app.py --cli
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/status` | Engine mode & number of indexed SOP chunks |
| `GET` | `/api/workflows` | List recent automated leave requests & support tickets |
| `POST` | `/api/chat` | Send `{"message": "..."}` and receive answer, citations & workflow record |
