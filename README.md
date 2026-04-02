# Sports Video Search (production-oriented MVP)

Hybrid **semantic + structured** search over sports clips: **Vertex AI** (Gemini + text embeddings), **PostgreSQL** for metadata filters, and **FAISS** (cosine via L2-normalized inner product) for vector retrieval. A **FastAPI** service exposes search, health, and readiness endpoints suitable for containers and **Google Cloud Run**.

## Architecture

1. **Query understanding** — Vertex Gemini extracts facets as JSON using the prompt in **`prompt/query_parser_prompt.txt`**. If Vertex is disabled, misconfigured, or errors, **empty facets** are returned (vector search still runs on the raw query).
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
  Parser->>Vertex: Gemini + prompt/query_parser_prompt.txt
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

- **Empty `q`** after strip → returns **empty ontology fields** (empty arrays / strings) plus **`raw: ""`** (no Vertex call).
- **LLM path** (when **`VERTEX_QUERY_PARSER_ENABLED`** is true **and** **`vertex_configured()`** is true): the full prompt is loaded from **`prompt/query_parser_prompt.txt`** (placeholder **`<<<USER_QUERY>>>`**). **`GenerativeModel.generate_content`** uses **`response_mime_type="application/json"`** and a **nested `response_schema`**: **`intent`**, **`entities`** (`players[]` with **`name`**, **`role`**, **`team`**, **`actions[]`** of **`type`**, **`modifier`**, **`object`**, **`outcome`**, **`position`**; **`ball`**; **`match_context`**), and **`filters`** (`time_range`, `event_type`, `video_type`). Action **`type`** uses the **fixed taxonomy** in the prompt. Validated as **`CricketQueryFacets`**; **`raw`** is always the original HTTP query for vector search.
- **Fallback**: if Vertex is off, not configured, the prompt file is missing, or the call fails, **`parse_query`** returns **empty facets** with **`raw`** set so **FAISS** still runs on the raw string.

### 4. Retrieval branches

**Structured (`app/db/postgres.py` — `fetch_metadata`)**

- If **no** usable structured facet is present (no **player/team/action** from **`entities`**, no **`filters.event_type` / `video_type`**, no year in **`filters.time_range`**, and no **ball** / **match_context** fields), returns **`[]`** immediately. When filters apply, rows are restricted to **`sport`** matching cricket.
- Otherwise builds a **`select(Clip)`** with **`ILIKE`** filters and optional **`season_year`**, capped by **`VECTOR_SEARCH_TOP_K`** from settings, and maps each **`Clip`** row to a **dict** (including **`vector_similarity: 0`**).

**Semantic (`app/db/vector_store.py` — `search_vectors`)**

- If the in-memory index is missing or empty, returns **`[]`**.
- Else **`embed_text(query)`** (`app/utils/embeddings.py`) → **`get_embedding_model()`** → Vertex **`get_embeddings`**, then **L2-normalize** the query vector, **FAISS** **`IndexFlatIP.search`**, map hits to metadata rows, and attach **`vector_similarity`** in **[0, 1]** from the inner product.

### 5. Health endpoints (`app/routes/health.py`)

- **`GET /health`** — constant **`{"status":"ok"}`** (liveness).
- **`GET /ready`** — opens **`engine.connect()`**, runs **`SELECT 1`**; on failure returns **503** JSON; on success includes **`vertex_configured`** and **`environment`**.

### 6. Ingest pipeline (`scripts/ingest.py`)

Runs **outside** the request path (CLI):

1. Optional **`--seed`**: if the **`clips`** table already has rows, skip seed; else insert demo **`Clip`** rows.
2. Optional **`--from-input`**: scan **`VIDEO_INPUT_DIR`** (default **`./input`**) recursively for video files (`.mp4`, `.mov`, `.mkv`, …), insert a **`Clip`** per new file (deduped by **`file://…`** URI in **`source_uri`**). Metadata is filename-derived; **`sport`** is set to **`cricket`** for search alignment.
3. **`Base.metadata.create_all`** + **`SessionLocal`**: load all **`Clip`** rows.
4. Build one **embedding string** per row (title, description, sport, player, action).
5. **`embed_texts`** (batched Vertex calls) → **`rebuild_index(embeddings, items)`** in **`vector_store`**, which normalizes vectors, builds **FAISS**, replaces in-memory state, and **`save_vector_index()`** to disk.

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
| `VERTEX_QUERY_PARSER_ENABLED` | `true`/`false` — if `false`, parser returns empty facets (skip LLM) |
| `DATABASE_URL` | SQLAlchemy URL for Postgres |
| `CREATE_TABLES_ON_STARTUP` | `true` to `create_all` on boot (handy for demos; prefer Alembic for long-term prod) |
| `FAISS_INDEX_PATH` / `FAISS_METADATA_PATH` | On-disk index + JSON sidecar |
| `VIDEO_INPUT_DIR` | Folder of source videos for **`ingest.py --from-input`** (default `./input`) |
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

Put your video files in **`input/`** (or set **`VIDEO_INPUT_DIR`**). Then ingest and build the index (Vertex required for embeddings):

```bash
# Register files under ./input as clips, then embed + FAISS
PYTHONPATH=. python scripts/ingest.py --from-input

# Optional: also load demo DB rows if the table is empty
PYTHONPATH=. python scripts/ingest.py --from-input --seed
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
  python scripts/ingest.py --from-input
# Videos on the host should live in ./input (mounted at /app/input)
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
│   │   ├── query_parser.py     # Vertex Gemini JSON facets; prompt from prompt/query_parser_prompt.txt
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
├── input/                      # Drop source videos here; git ignores contents except .gitkeep
├── prompt/
│   └── query_parser_prompt.txt # LLM instructions + <<<USER_QUERY>>> placeholder
├── scripts/
│   └── ingest.py               # --seed / --from-input; embed clips; write FAISS + JSON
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
| `app/config.py` | Single **`get_settings()`** cache: GCP/Vertex, Postgres, **`video_input_dir`**, FAISS paths, feature flags, CORS, environment name, log level. |
| `app/logging_config.py` | **`configure_logging()`** — attaches a stdout handler and uses `LOG_LEVEL`. |
| `app/routes/health.py` | **Liveness** (`/health`) and **readiness** (`/ready` runs `SELECT 1` and reports `vertex_configured`). |
| `app/routes/search.py` | Validates `q`, runs **parse → retrieve → rank → summarize**, returns JSON (`query`, `parsed`, `results`, `summary`). |
| `app/services/query_parser.py` | Loads **`prompt/query_parser_prompt.txt`**, calls **Vertex** for **nested JSON** (`intent`, `entities`, `filters`) plus **`raw`**. Empty facets if LLM unavailable. |
| `app/services/retrieval.py` | Calls **`fetch_metadata`** and **`search_vectors`**, concatenates, **dedupes** by stable key (`id` or title/URI). |
| `app/services/ranking.py` | Assigns each candidate a **`score`** from editorial metrics, **vector_similarity**, and **facet match** bonuses, then sorts descending. |
| `app/services/llm.py` | Builds a short **Gemini** summary from the top ranked clips; degrades gracefully if Vertex is not configured or the call fails. |
| `app/services/vertex_ai_client.py` | **`ensure_vertex_initialized`**, lazy **`get_embedding_model`** / **`get_generative_model`**, **`vertex_configured()`** helper. |
| `app/models/schema.py` | Pydantic models for **documentation** and optional response validation (`ClipResult`, `ParsedQuery`, `SearchResponse`). |
| `app/db/base.py` | Shared SQLAlchemy **`Base`** for metadata / migrations. |
| `app/db/orm.py` | **`Clip`** table: identity, text fields, sport metadata, ranking signals, `source_uri`, timestamps. |
| `app/db/session.py` | **`engine`** (pool, pre-ping) and **`SessionLocal`** factory; **`get_db`** generator for future dependency injection. |
| `app/db/postgres.py` | **`fetch_metadata(parsed_query)`** — maps **`entities.players`** (names, teams, action types) and **`filters`** (event_type, video_type, time_range year) to **`Clip`** columns. |
| `app/db/vector_store.py` | **FAISS** index + JSON sidecar: **`load_vector_index`**, **`search_vectors`**, **`save_vector_index`**, **`rebuild_index`** (ingest). |
| `app/utils/embeddings.py` | **`embed_text` / `embed_texts`** via Vertex; **`l2_normalize`** for cosine-style search. |
| `scripts/ingest.py` | CLI: **`--seed`**, **`--from-input`** (videos under **`VIDEO_INPUT_DIR`**), reads all **`Clip`** rows, embeds text, **`rebuild_index`**. |
| `requirements.txt` | Pinned/ranged dependencies (FastAPI, SQLAlchemy, FAISS, Vertex SDK, etc.). |
| `Dockerfile` | Production-style image: install deps, copy `app` + `scripts`, run **uvicorn** on **`PORT`**. |
| `docker-compose.yml` | **Postgres** + **api** service, shared volume for FAISS files under `/app/data`. |
| `.env.example` | Copy-paste template for all major env vars. |

Package **`__init__.py`** files mark directories as Python packages so imports like `app.routes.search` resolve correctly.

## License

Use and modify per your organization’s policy.
