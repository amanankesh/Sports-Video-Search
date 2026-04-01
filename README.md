# Sports Video Search (production-oriented MVP)

Hybrid **semantic + structured** search over sports clips: **Vertex AI** (Gemini + text embeddings), **PostgreSQL** for metadata filters, and **FAISS** (cosine via L2-normalized inner product) for vector retrieval. A **FastAPI** service exposes search, health, and readiness endpoints suitable for containers and **Google Cloud Run**.

## Architecture

1. **Query understanding** — Vertex Gemini extracts facets (`sport`, `player`, `team`, `action`, `competition`, `year`, `intent`, `keywords`) as JSON. If Vertex is unavailable, a small **rule-based** parser is used.
2. **Retrieval** — Postgres applies structured filters when facets are present; FAISS returns top‑K by embedding similarity. Results are **deduped** by clip `id`.
3. **Ranking** — Weighted blend of editorial signals (`action_score`, `visual_quality`, etc.), **vector similarity**, and **facet match bonuses**.
4. **Answer** — Vertex Gemini summarizes the top hits in neutral, sports-appropriate language.

```mermaid
flowchart LR
  Q[User query] --> P[Vertex parse]
  P --> PG[(Postgres)]
  P --> F[FAISS]
  PG --> R[Merge + rank]
  F --> R
  R --> S[Vertex summary]
```

## Detailed code flow

### 1. Process startup (`app/main.py` lifespan)

When **uvicorn** loads `app.main:app`, FastAPI runs the **`lifespan`** context manager **once** before accepting traffic:

1. **`configure_logging()`** (`app/logging_config.py`) — attaches a stdout log handler and applies **`LOG_LEVEL`**.
2. **`get_settings()`** (`app/config.py`) — loads and caches **pydantic-settings** from the environment / `.env`.
3. **`ensure_vertex_initialized()`** (`app/services/vertex_ai_client.py`) — if **`GOOGLE_CLOUD_PROJECT`** is set, calls **`vertexai.init(project, location)`** so later Vertex calls succeed. If the project is missing, a warning is logged and Vertex is skipped until configured.
4. **`load_vector_index()`** (`app/db/vector_store.py`) — if **`FAISS_INDEX_PATH`** and **`FAISS_METADATA_PATH`** exist and are consistent (`ntotal` == number of metadata rows), loads the **FAISS** index and in-memory metadata list; otherwise vector search returns empty until ingest.
5. If **`CREATE_TABLES_ON_STARTUP`** is `true`, **`Base.metadata.create_all(engine)`** creates missing tables (**`Clip`** in `app/db/orm.py`) using **`engine`** from **`app/db/session.py`**.

After **`yield`**, the app serves requests. **CORS** middleware is added at import time only when **`CORS_ORIGINS`** is non-empty.

### 2. Search request (`GET /search` or `GET /v1/search`)

Both paths use the same **`APIRouter`** in **`app/routes/search.py`**. The handler runs this **synchronous** pipeline:

| Step | Function / module | What happens |
|------|---------------------|--------------|
| 1 | **`parse_query(q)`** — `app/services/query_parser.py` | Produces a **facet dict** including **`raw`** (original query). See §3. |
| 2 | **`retrieve_candidates(parsed)`** — `app/services/retrieval.py` | Calls **`fetch_metadata(parsed)`** then **`search_vectors(parsed["raw"])`**, concatenates lists, **dedupes** by **`id`** or **`title|source_uri`**. |
| 3 | **`rank_results(parsed, candidates)`** — `app/services/ranking.py` | For each dict, sets **`score`** via **`compute_score(item, parsed)`** (editorial fields + **`vector_similarity`** + facet bonuses), then **sorts descending** by **`score`**. **Mutates** dicts in place. |
| 4 | **`generate_response(q, ranked[:5])`** — `app/services/llm.py` | If there are no results, returns a fixed “no clips” string. Otherwise calls **Vertex Gemini** (via **`get_generative_model()`**) with a prompt built from titles/metadata; if Vertex is not configured or the call errors, returns a safe fallback string. |
| 5 | Response | JSON: **`query`**, **`parsed`**, **`results`** (first **10** ranked rows), **`summary`**. |

FastAPI validates **`q`** (**1–2000** chars) before the handler runs. Unexpected errors are logged and surfaced as **HTTP 500** with **`{"detail":"Search failed"}`**; **`HTTPException`** responses are passed through by the global handler in **`main.py`**.

```mermaid
sequenceDiagram
  participant Client
  participant Search as routes/search.py
  participant Parser as query_parser
  participant Ret as retrieval
  participant PG as postgres.py
  participant VS as vector_store
  participant Emb as embeddings
  participant Rank as ranking
  participant LLM as llm.py
  participant Vertex as vertex_ai_client

  Client->>Search: GET /search?q=...
  Search->>Parser: parse_query(q)
  Parser->>Vertex: optional Gemini (JSON facets)
  Parser-->>Search: parsed dict
  Search->>Ret: retrieve_candidates(parsed)
  Ret->>PG: fetch_metadata(parsed)
  PG-->>Ret: structured rows (or [])
  Ret->>VS: search_vectors(raw)
  VS->>Emb: embed_text(raw)
  Emb->>Vertex: get_embedding_model()
  VS-->>Ret: semantic rows + vector_similarity
  Ret-->>Search: merged, deduped list
  Search->>Rank: rank_results(parsed, candidates)
  Rank-->>Search: sorted list (score set)
  Search->>LLM: generate_response(q, top 5)
  LLM->>Vertex: get_generative_model()
  LLM-->>Search: summary text
  Search-->>Client: JSON results + summary
```

### 3. Query parsing branches (`app/services/query_parser.py`)

- **Empty `q`** after strip → returns a dict of **`None`** / empty **`keywords`** and **`raw: ""`** (no Vertex call).
- **Vertex path** (when **`VERTEX_QUERY_PARSER_ENABLED`** is true **and** **`vertex_configured()`** is true): **`_vertex_parse`** uses **`GenerativeModel.generate_content`** with **`response_mime_type="application/json"`**, then parses JSON into the facet dict and sets **`raw`** to the original query.
- **Fallback**: on any Vertex error or when disabled / not configured, **`_rule_based_parse`** fills a smaller set of fields using substring / regex heuristics (e.g. **`kohli`**, **`cover drive`**, year).

### 4. Retrieval branches

**Structured (`app/db/postgres.py` — `fetch_metadata`)**

- If **no** structured facet is present (**`sport`**, **`player`**, **`team`**, **`action`**, **`competition`**, or **`year`**), returns **`[]`** immediately (avoids unfiltered full-table reads).
- Otherwise builds a **`select(Clip)`** with **`ILIKE`** filters and optional **`season_year`**, capped by **`VECTOR_SEARCH_TOP_K`** from settings, and maps each **`Clip`** row to a **dict** (including **`vector_similarity: 0`**).

**Semantic (`app/db/vector_store.py` — `search_vectors`)**

- If the in-memory index is missing or empty, returns **`[]`**.
- Else **`embed_text(query)`** (`app/utils/embeddings.py`) → **`get_embedding_model()`** → Vertex **`get_embeddings`**, then **L2-normalize** the query vector, **FAISS** **`IndexFlatIP.search`**, map hits to metadata rows, and attach **`vector_similarity`** in **[0, 1]** from the inner product.

### 5. Health endpoints (`app/routes/health.py`)

- **`GET /health`** — constant **`{"status":"ok"}`** (liveness).
- **`GET /ready`** — opens **`engine.connect()`**, runs **`SELECT 1`**; on failure returns **503** JSON; on success includes **`vertex_configured`** and **`environment`**.

### 6. Ingest pipeline (`scripts/ingest.py`)

Runs **outside** the request path (CLI):

1. Parse **`--seed`**: if the **`clips`** table already has rows, skip seed; else insert demo **`Clip`** rows.
2. **`Base.metadata.create_all`** + **`SessionLocal`**: load all **`Clip`** rows.
3. Build one **embedding string** per row (title, description, sport, player, action).
4. **`embed_texts`** (batched Vertex calls) → **`rebuild_index(embeddings, items)`** in **`vector_store`**, which normalizes vectors, builds **FAISS**, replaces in-memory state, and **`save_vector_index()`** to disk.

**Restart the API** (or redeploy) after ingest so **`load_vector_index()`** runs again and picks up new files.

## Requirements

- Python **3.11+**
- **Google Cloud** project with **Vertex AI API** enabled
- **Application Default Credentials** locally (`gcloud auth application-default login`) or a **service account** with Vertex AI User (and storage if you use GCS URIs)
- **PostgreSQL** 14+ (local or managed)

## Configuration

Environment variables (see [`.env.example`](./.env.example)):

| Variable | Purpose |
|----------|---------|
| `GOOGLE_CLOUD_PROJECT` | GCP project for Vertex AI |
| `VERTEX_AI_LOCATION` | Region (e.g. `us-central1`) |
| `VERTEX_GEMINI_MODEL` | Gemini model id (default `gemini-1.5-flash`) |
| `VERTEX_EMBEDDING_MODEL` | Embedding model (default `text-embedding-004`) |
| `VERTEX_QUERY_PARSER_ENABLED` | `true`/`false` — disable to force rule-only parsing |
| `DATABASE_URL` | SQLAlchemy URL for Postgres |
| `CREATE_TABLES_ON_STARTUP` | `true` to `create_all` on boot (handy for demos; prefer Alembic for long-term prod) |
| `FAISS_INDEX_PATH` / `FAISS_METADATA_PATH` | On-disk index + JSON sidecar |
| `CORS_ORIGINS` | Comma-separated allowed origins (empty = no CORS middleware) |

## Local development

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set GOOGLE_CLOUD_PROJECT and DATABASE_URL

# Terminal A: Postgres (or use docker compose up db -d)
# Terminal B:
export GOOGLE_APPLICATION_CREDENTIALS=...   # if not using gcloud ADC
uvicorn app.main:app --reload --host 0.0.0.0 --port 8080
```

**Ingest demo data + build FAISS** (requires Vertex for embeddings):

```bash
PYTHONPATH=. python scripts/ingest.py --seed
```

Restart the API (or redeploy) after ingest so it reloads the FAISS files from disk.

### API

- `GET /health` — liveness
- `GET /ready` — DB connectivity + `vertex_configured` flag
- `GET /search?q=...` — legacy path
- `GET /v1/search?q=...` — versioned path  
  Response: `query`, `parsed`, `results` (up to 10), `summary`.

## Docker

```bash
docker compose build
docker compose up
```

Set `GOOGLE_CLOUD_PROJECT` in your shell or a `.env` file next to `docker-compose.yml`. For Vertex calls from the container, provide credentials (e.g. mount a JSON key and set `GOOGLE_APPLICATION_CREDENTIALS` inside the container).

**Indexing inside Docker** (one-off):

```bash
docker compose run --rm -e PYTHONPATH=/app api \
  python scripts/ingest.py --seed
```

## Google Cloud Run (outline)

1. Build and push the image (Artifact Registry).
2. Deploy a Cloud Run service with the same env vars as above.
3. Attach a **runtime service account** with **Vertex AI User**. Cloud Run sets **`PORT`**; the container entrypoint uses `${PORT:-8080}`.
4. Use **Cloud SQL** (or AlloyDB) for `DATABASE_URL` via the Cloud SQL Auth Proxy or connector.
5. Store the FAISS bundle on a **volume** or rebuild index from a **batch job** writing to **Cloud Storage**, then download at startup—at scale, consider **Vertex AI Vector Search** instead of on-disk FAISS.

## Production checklist

- [ ] Replace `CREATE_TABLES_ON_STARTUP` with **Alembic** (or other) migrations.
- [ ] Add auth (API keys, OAuth2 proxy, or Cloud Run IAM) in front of `/v1/search`.
- [ ] Tune `VECTOR_SEARCH_TOP_K`, ranking weights, and embedding model for your catalog.
- [ ] Centralize logs (Cloud Logging / OpenTelemetry) and metrics (latency, Vertex errors, pool usage).
- [ ] Back up Postgres and version FAISS artifacts with your clip releases.
- [ ] Optional: swap FAISS for **Matching Engine** / **Vector Search** for managed scaling.

## Code structure

Layout of this repository (application code only):

```
Conversational_Video_Search/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app entry: routers, CORS, lifespan, error handling
│   ├── config.py               # Settings via pydantic-settings (env / .env)
│   ├── logging_config.py       # Root logger + stdout formatting
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── health.py           # GET /health, GET /ready
│   │   └── search.py           # GET /search and /v1/search orchestration
│   ├── services/
│   │   ├── __init__.py
│   │   ├── query_parser.py     # Vertex Gemini JSON facets + rule-based fallback
│   │   ├── retrieval.py        # Merges Postgres + FAISS results, dedupes by clip id
│   │   ├── ranking.py          # Scores clips (signals + vector + facet bonuses)
│   │   ├── llm.py              # Vertex Gemini answer / summary over top hits
│   │   └── vertex_ai_client.py # vertexai.init + shared embedding / generative models
│   ├── models/
│   │   ├── __init__.py
│   │   └── schema.py           # Pydantic types for API / docs (e.g. ClipResult, ParsedQuery)
│   ├── db/
│   │   ├── __init__.py
│   │   ├── base.py             # SQLAlchemy DeclarativeBase
│   │   ├── orm.py              # ORM model: Clip (metadata + quality scores)
│   │   ├── session.py          # Engine + SessionLocal (pooling)
│   │   ├── postgres.py         # Structured fetch: filters from parsed query → dict rows
│   │   └── vector_store.py     # FAISS load/save/search + rebuild_index for ingest
│   └── utils/
│       ├── __init__.py
│       └── embeddings.py       # Vertex text embeddings (batch) + L2 normalize helper
├── scripts/
│   └── ingest.py               # Optional --seed demo rows; embed clips; write FAISS + JSON
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container image (uvicorn, non-root user, FAISS deps)
├── docker-compose.yml          # Postgres + API + faiss_data volume
├── .env.example                # Documented environment variables
├── .dockerignore
└── README.md
```

### What each file does

| Path | Role |
|------|------|
| `app/main.py` | Builds the FastAPI app, wires **lifespan** (logging, Vertex init, FAISS load, optional `create_all`), **CORS** when `CORS_ORIGINS` is set, mounts **health** and **search** routers (`/v1/search` and legacy `/search`), and a top-level **exception** handler that preserves `HTTPException` responses. |
| `app/config.py` | Single **`get_settings()`** cache: GCP/Vertex, Postgres, FAISS paths, feature flags, CORS, environment name, log level. |
| `app/logging_config.py` | **`configure_logging()`** — attaches a stdout handler and uses `LOG_LEVEL`. |
| `app/routes/health.py` | **Liveness** (`/health`) and **readiness** (`/ready` runs `SELECT 1` and reports `vertex_configured`). |
| `app/routes/search.py` | Validates `q`, runs **parse → retrieve → rank → summarize**, returns JSON (`query`, `parsed`, `results`, `summary`). |
| `app/services/query_parser.py` | Turns natural language into **facets** (Vertex JSON or rules): `sport`, `player`, `team`, `action`, `competition`, `year`, `intent`, `keywords`, plus `raw`. |
| `app/services/retrieval.py` | Calls **`fetch_metadata`** and **`search_vectors`**, concatenates, **dedupes** by stable key (`id` or title/URI). |
| `app/services/ranking.py` | Assigns each candidate a **`score`** from editorial metrics, **vector_similarity**, and **facet match** bonuses, then sorts descending. |
| `app/services/llm.py` | Builds a short **Gemini** summary from the top ranked clips; degrades gracefully if Vertex is not configured or the call fails. |
| `app/services/vertex_ai_client.py` | **`ensure_vertex_initialized`**, lazy **`get_embedding_model`** / **`get_generative_model`**, **`vertex_configured()`** helper. |
| `app/models/schema.py` | Pydantic models for **documentation** and optional response validation (`ClipResult`, `ParsedQuery`, `SearchResponse`). |
| `app/db/base.py` | Shared SQLAlchemy **`Base`** for metadata / migrations. |
| `app/db/orm.py` | **`Clip`** table: identity, text fields, sport metadata, ranking signals, `source_uri`, timestamps. |
| `app/db/session.py` | **`engine`** (pool, pre-ping) and **`SessionLocal`** factory; **`get_db`** generator for future dependency injection. |
| `app/db/postgres.py` | **`fetch_metadata(parsed_query)`** — applies **ILIKE** / year filters when facets exist; returns list of dicts aligned with ranking. |
| `app/db/vector_store.py` | **FAISS** index + JSON sidecar: **`load_vector_index`**, **`search_vectors`**, **`save_vector_index`**, **`rebuild_index`** (ingest). |
| `app/utils/embeddings.py` | **`embed_text` / `embed_texts`** via Vertex; **`l2_normalize`** for cosine-style search. |
| `scripts/ingest.py` | CLI: **`--seed`** demo clips (if DB empty), reads all **`Clip`** rows, embeds text, **`rebuild_index`**. |
| `requirements.txt` | Pinned/ranged dependencies (FastAPI, SQLAlchemy, FAISS, Vertex SDK, etc.). |
| `Dockerfile` | Production-style image: install deps, copy `app` + `scripts`, run **uvicorn** on **`PORT`**. |
| `docker-compose.yml` | **Postgres** + **api** service, shared volume for FAISS files under `/app/data`. |
| `.env.example` | Copy-paste template for all major env vars. |

Package **`__init__.py`** files mark directories as Python packages so imports like `app.routes.search` resolve correctly.

## License

Use and modify per your organization’s policy.
