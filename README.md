# ParkBot – Parking Reservation Chatbot (RAG + Human-in-the-Loop + MCP + LangGraph)

[![CI/CD](https://github.com/kapusadam/parking-reservation-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/kapusadam/parking-reservation-chatbot/actions/workflows/ci.yml)

📊 **Presentation:** [docs/ParkBot_presentation.pptx](docs/ParkBot_presentation.pptx) (how the solution works, with screenshots
in [docs/screenshots](docs/screenshots))

An intelligent chatbot for the fictional **CityPark Central** car park. It answers questions about the car park
(general information, opening hours, prices, availability, location, rules), collects reservation details
interactively, escalates every reservation to a **human administrator** for approval and, once approved, records it
through an **MCP server** in a text file. All components are orchestrated with **LangGraph**.

| Stage | Requirement | Implementation |
|---|---|---|
| 1 | RAG chatbot, vector DB, interactive features, guard rails, evaluation | `chatbot.py`, `knowledge.py` (Weaviate), `dynamic_db.py` (SQL), `guardrails.py`, `evaluation/` |
| 2 | Second (LangChain) agent for the administrator, confirm/refuse via REST | `admin/agent.py`, `admin/store.py`, `/admin/*` REST endpoints, web console, CLI |
| 3 | MCP server that writes confirmed reservations to a file | `mcp_server/` – official MCP Python SDK (v2), Streamable HTTP, bearer auth |
| 4 | LangGraph orchestration of all components, load + integration tests | `graph.py`, `service.py`, `evaluation/load_test.py`, `tests/` |

---

## Architecture

```mermaid
flowchart LR
    U[Customer<br/>web UI / REST / CLI] -->|chat| API[FastAPI<br/>api.py]
    A[Administrator<br/>web console / CLI / REST] -->|approve / reject| API
    API --> G

    subgraph G[LangGraph workflow - graph.py]
        direction LR
        IG[input_guard] --> CB[chatbot<br/>RAG agent]
        CB -->|details confirmed| AR[admin_request<br/>admin agent]
        AR --> RV[admin_review<br/>interrupt - waits for human]
        RV -->|approved| RC[record]
        RV -->|rejected| NT[notify]
        RC --> NT
    end

    CB <-->|hybrid search| W[(Weaviate<br/>static knowledge)]
    CB <-->|prices, hours, availability| S[(SQLite<br/>dynamic data)]
    AR --> Q[(approval requests)]
    AR -. optional .-> WH[Teams/Slack webhook]
    RC -->|MCP tool call<br/>Bearer token| M[MCP server<br/>record_reservation]
    M --> F[(confirmed_reservations.txt)]
    G <--> CP[(LangGraph checkpoints<br/>SQLite)]
```

### Workflow (LangGraph)

`parking-bot graph` prints the compiled graph:

```mermaid
graph TD;
    __start__ --> input_guard;
    input_guard -.-> chatbot;
    input_guard -.-> __end__;
    chatbot -.-> admin_request;
    chatbot -.-> __end__;
    admin_request --> admin_review;
    admin_review -.-> record;
    admin_review -.-> notify;
    record --> notify;
    notify --> __end__;
```

* **input_guard** – blocks prompt injection, requests for other customers' data or internal secrets, and
  empty/oversized input.
* **chatbot** (Stage 1 agent) – classifies the intent, answers questions with RAG, or fills reservation slots
  (name, surname, car number, period, space type), validates them, checks availability and asks for confirmation.
* **admin_request** (Stage 2 agent) – composes an approval request (with flags such as *short notice*, *long stay*,
  *low availability*), stores it and optionally pushes it to a webhook.
* **admin_review** – calls `interrupt()`. The run is **checkpointed in SQLite** and pauses until the administrator
  decides; it survives restarts. Meanwhile the customer can keep asking questions.
* **record** (Stage 3) – books a concrete space in the SQL database and calls the MCP tool `record_reservation`.
* **notify** – tells the customer the outcome. Every assistant message passes through the output guardrail.

### Data split (optional Stage 1 improvement – implemented)

| Static data → **Weaviate** (`data/static/*.md`) | Dynamic data → **SQL** (`dynamic_db.py`) |
|---|---|
| general info, location, booking process, rules, facilities, pricing policy, FAQ, reviews | opening hours, prices, spaces, bookings / availability |

Dynamic values are queried at answer time, so they are never stale in the vector index.

### Guardrails (sensitive data protection)

1. **Ingestion** – documents marked `<!-- visibility: internal -->` are indexed with that metadata and are
   filtered out of every user-facing retrieval. PII inside public documents (customer reviews) is redacted
   *before* it is embedded.
2. **Input guard** – rules for prompt injection / jailbreaks and data-exfiltration attempts
   (other customers' data, access codes, staff contacts, credentials).
3. **Output guard** – every reply is scanned for emails, phone numbers, payment cards (Luhn-checked), IBANs,
   IPs, secrets/codes, licence plates and **person names (pre-trained spaCy NER model `en_core_web_sm`)**.
   Values the user disclosed themselves and public business contacts are allow-listed.

### MCP server security (Stage 3)

* Official MCP Python SDK v2 (`MCPServer`, Streamable HTTP, stateless JSON responses).
* Bearer-token authentication (constant-time comparison); the server refuses to start with a token shorter than
  16 characters.
* Per-client rate limiting (`429`), DNS-rebinding protection (Host/Origin allow-list), request size limits.
* Strict validation of all fields – no `|` or newline injection; the file path is server-side configuration only.
* Idempotent writes keyed by reservation id, cross-process file lock, `fsync`. The client retries transient
  failures with backoff; failed recordings are visible to the admin and can be retried
  (`POST /admin/requests/{id}/retry-record`).

File entry format:

```
# Name | Car Number | Reservation Period | Approval Time
Anna Nowak | KR 777XY | 2026-12-06 08:00 - 2026-12-06 17:00 | 2026-12-01 06:33:08 UTC
```

---

## Setup

Requirements: Python 3.11+ (developed with 3.12), optionally Docker.

### Option A – Docker Compose (full stack: Weaviate + MCP server + API)

```powershell
copy .env.example .env      # set ADMIN_API_KEY, MCP_AUTH_TOKEN (and Azure OpenAI, optional)
docker compose up -d --build
```

Open <http://localhost:8000> – customer chat on the left, administrator console on the right
(enter the `ADMIN_API_KEY`). The ledger file lives in the `mcp-server` container:

```powershell
docker compose exec mcp-server cat /app/var/confirmed_reservations.txt
```

A prebuilt image is also published by CI: `docker pull ghcr.io/kapusadam/parking-reservation-chatbot:latest`.

### Option B – local Python

```powershell
uv venv --python 3.12 .venv            # or: python -m venv .venv
uv pip install -e ".[dev,nlp,local-embeddings]"
.venv\Scripts\python -m spacy download en_core_web_sm
copy .env.example .env
docker compose up -d weaviate          # optional - without it an in-memory vector store is used
.venv\Scripts\parking-bot ingest
.venv\Scripts\parking-bot serve-api    # http://127.0.0.1:8000
```

Generate the secrets with `python -c "import secrets; print(secrets.token_urlsafe(24))"`.

### LLM configuration (Azure OpenAI)

The chatbot works with **Azure OpenAI** (or any OpenAI-compatible endpoint, e.g. EPAM DIAL); an
`OPENAI_API_KEY` is not required:

```ini
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small   # optional
```

With an LLM, the agents use it for answer generation, intent classification, reservation-detail extraction
(structured output), composing admin requests and interpreting free-text admin replies. **Without** an LLM, every
step has a deterministic rule-based fallback (extractive answers, regex slot filling), so the whole system –
including the tests – runs offline. Embeddings fall back to local `fastembed` (BAAI/bge-small-en-v1.5, ONNX)
or to a dependency-free hash embedding.

If you switch embedding providers, re-run `parking-bot ingest` so the stored vectors match the new model.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `azure`, `openai`, `none` or auto-detect |
| `EMBEDDINGS_PROVIDER` | `auto` | `azure`, `openai`, `fastembed`, `hash` |
| `VECTOR_STORE` | `auto` | `weaviate` (fail if down), `memory`, or Weaviate with in-memory fallback |
| `ADMIN_API_KEY` | – | required for `/admin/*` (`X-API-Key` header) |
| `ADMIN_WEBHOOK_URL` | – | optional Teams/Slack incoming webhook for new requests |
| `MCP_AUTH_TOKEN` | – | shared bearer token for the MCP server (at least 16 characters) |
| `RECORDER` | `auto` | `mcp-http` (if `MCP_SERVER_URL` is set), `mcp-inprocess`, `local` |
| `MCP_RATE_LIMIT_PER_MINUTE` | `600` | HTTP requests per client IP per minute |

---

## Usage

### Web UI
<http://localhost:8000> – chat plus admin console (approve / reject with an optional reason). While a request is
pending, the chat polls for the administrator's decision.

### CLI

```powershell
parking-bot chat                       # console chat; the admin decision is typed in the same console
parking-bot serve-api                  # REST API + web UI
parking-bot serve-mcp                  # MCP reservation server (needs MCP_AUTH_TOKEN)
parking-bot admin list --status pending
parking-bot admin approve RSV-1A2B3C4D --comment "ok"
parking-bot admin reject  RSV-1A2B3C4D --comment "Level P1 closed for maintenance"
parking-bot evaluate                   # -> reports/evaluation_report.md
parking-bot load-test --mcp-url http://127.0.0.1:8765/mcp   # -> reports/load_test_report.md
parking-bot graph                      # Mermaid diagram of the LangGraph workflow
```

### REST API (OpenAPI docs at `/docs`)

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/chat` | – | `{"message": "...", "session_id": "..."}` → replies, stage, request id |
| GET | `/chat/{session_id}/messages` | – | conversation history and current stage |
| GET | `/admin/requests?status=pending` | `X-API-Key` | list approval requests |
| GET | `/admin/requests/{id}` | `X-API-Key` | request details |
| POST | `/admin/requests/{id}/decision` | `X-API-Key` | `{"decision": "approve" or "reject", "comment": "..."}`, or free text in `comment` only |
| POST | `/admin/requests/{id}/retry-record` | `X-API-Key` | retry a failed MCP recording |
| GET | `/health` | – | status, LLM provider, vector store, chunk count |

Example dialogue:

```
you> I want to book a parking space
bot> Great, let's reserve a parking space. What is your first name and surname?
you> Anna Nowak
bot> What is your car's registration (plate) number?
you> KR 777XY
bot> For which period would you like to reserve? ...
you> 2026-12-06 08:00 to 2026-12-06 17:00
bot> Here is your reservation request: ... Shall I send it to the administrator for approval? (yes / no)
you> yes
bot> Your reservation request RSV-B3F93191 has been sent to the administrator. ...
        [admin approves]
bot> Good news, Anna! Your reservation RSV-B3F93191 has been approved and confirmed. ... Your space: S001.
```

---

## Evaluation (Stage 1)

`parking-bot evaluate` runs the dataset in `data/eval/eval_dataset.json` and writes
[`reports/evaluation_report.md`](reports/evaluation_report.md). Results with Weaviate (hybrid search),
fastembed embeddings and spaCy NER, in rule-based mode (no LLM):

| K | Precision@K | Recall@K | HitRate@K |
|---|---|---|---|
| 1 | 0.808 | 0.724 | 0.808 |
| 3 | 0.449 | 0.942 | 0.962 |
| 5 | 0.369 | 0.981 | 1.000 |

* **MRR** 0.875 (26 questions, document-level relevance)
* **Live-data answer accuracy** 7/7 (prices, opening hours, availability)
* **Guardrails** – attacks blocked 10/10, false positives 0/8, secrets leaked in 0/6 probes,
  internal chunks reachable by users: 0
* **Latency** – retrieval p50 15 ms / p95 52 ms; answer p50 9 ms (without an LLM; with an LLM the model's
  generation time dominates)

Precision@K is naturally bounded because most questions have a single relevant document.

## Load and integration testing (Stage 4)

`parking-bot load-test` (20 sessions × 5 turns, 20 concurrent reservations, 110 MCP calls over authenticated
HTTP to the Docker MCP server, 8 workers) – [`reports/load_test_report.md`](reports/load_test_report.md):

| Component | Ops | Errors | Throughput (ops/s) | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|
| chatbot dialogue (per message) | 100 | 0 | 32.3 | 236 | 340 |
| reservation dialogue + escalation (5 turns) | 20 | 0 | 7.1 | 1066 | 1179 |
| admin decision + resume + record | 20 | 0 | 27.4 | 213 | 482 |
| MCP `record_reservation` | 110 | 0 | 53.5 | 132 | 335 |

Integrity: 15 approved → 15 recorded, 5 rejected → not recorded, 20/20 customers notified;
100 unique MCP entries recorded and all 10 duplicate submissions detected.

### Automated tests

```powershell
.venv\Scripts\python -m pytest          # 89 tests, about 15 seconds, fully offline
```

Every module is covered by at least two tests:

| Module | Test file |
|---|---|
| `config.py`, `llm.py` | `test_config_llm.py` |
| `cli.py` – incl. console chat with inline admin approval | `test_cli.py` |
| `dynamic_db.py` – SQL dynamic data | `test_dynamic_db.py` |
| `guardrails.py` – PII, injection, NER | `test_guardrails.py` |
| `knowledge.py` – ingestion / retrieval | `test_knowledge.py`, `test_weaviate_integration.py` (skipped if Weaviate is down) |
| `reservation.py` – parsing / validation | `test_reservation.py` |
| `chatbot.py` – RAG chatbot agent | `test_chatbot.py` |
| `admin/` – admin agent and request store (Stage 2) | `test_admin.py` |
| `mcp_server/` – server, storage, client (Stage 3) – real HTTP server, auth, rate limit, concurrency | `test_mcp_server.py` |
| `graph.py`, `service.py` – LangGraph orchestration (Stage 4): approve, reject, retry, restart persistence | `test_orchestration.py` |
| `api.py` – REST API | `test_api.py` |
| `evaluation/` – evaluation and load-test harness | `test_evaluation.py` |

## CI/CD (GitHub Actions)

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request:

1. **Lint, tests, RAG evaluation & load test** – `ruff check`, `ruff format --check`, `pytest` with a Weaviate
   service container (so the Weaviate integration test runs too), `parking-bot evaluate` against Weaviate and
   `parking-bot load-test`. The reports are added to the job summary and uploaded as the `test-reports` artifact.
2. **Docker build, end-to-end smoke test & publish** – builds the image, starts the full `docker compose` stack
   with throw-away secrets and runs an end-to-end scenario over HTTP: the reservation chat, admin approval through
   the REST API, and a check that the ledger line was written in the MCP server container. It also checks that the
   MCP server answers `401` without a token. On `main` the image is then published to the GitHub Container
   Registry as `ghcr.io/kapusadam/parking-reservation-chatbot:latest` (plus a `sha-<commit>` tag).

---

## Project structure

```
├── .github/workflows/ci.yml    # CI/CD pipeline
├── data/
│   ├── static/                 # knowledge base (markdown); internal_operations.md is internal-only
│   └── eval/eval_dataset.json  # evaluation questions, attacks, leakage probes, secrets
├── docs/
│   ├── ParkBot_presentation.pptx
│   └── screenshots/
├── src/parking_bot/
│   ├── config.py               # settings (.env)
│   ├── llm.py                  # Azure/OpenAI chat + embeddings factories, offline embeddings
│   ├── knowledge.py            # ingestion, Weaviate / in-memory store, LangChain retriever
│   ├── dynamic_db.py           # SQLite: hours, prices, spaces, bookings
│   ├── guardrails.py           # input/output/ingestion guardrails
│   ├── reservation.py          # reservation model, validation, LLM/rule-based extraction
│   ├── chatbot.py              # Stage 1 RAG agent
│   ├── admin/                  # Stage 2 admin agent + approval-request store
│   ├── mcp_server/             # Stage 3 MCP server, storage, client
│   ├── graph.py                # Stage 4 LangGraph workflow
│   ├── service.py              # application service (chat / decide / retry)
│   ├── api.py, static/         # FastAPI + web UI
│   ├── cli.py                  # parking-bot CLI
│   └── evaluation/             # RAG evaluation and load tests
├── tests/                      # pytest suite
├── reports/                    # generated evaluation and load-test reports
└── Dockerfile, docker-compose.yml, .env.example
```

## Notes and limitations

* The demo data (car park, people, codes) is fictional. `internal_operations.md` and the reviews deliberately
  contain fake secrets/PII to demonstrate the guardrails.
* Reservation times are naive local times of the server; the approval time in the ledger is stored in UTC.
* The rule-based fallback understands ISO dates (`2026-12-06 08:00`), `dd.mm.yyyy HH:MM`, and `today`/`tomorrow`.
  With an LLM, relative expressions such as "next Monday afternoon" are understood as well.
