# AnswerWorks

One interface (API + UI) for working with several AI models, with retrieval-augmented generation (RAG) so answers can be grounded in your own documents.

FastAPI backend · Streamlit frontend · PostgreSQL + pgvector · configuration in YAML, secrets in `.env`.

## Contents

- [Features](#features)
- [Features in detail](#features-in-detail)
  - [Known limits](#known-limits)
- [Prerequisites](#prerequisites)
- [Quickstart](#quickstart)
  - [Clean up the local run](#clean-up-the-local-run)
  - [Run with Docker Compose](#run-with-docker-compose)
- [Tutorials](#tutorials)
- [API access in short](#api-access-in-short)
  - [The standalone demo page](#the-standalone-demo-page)
- [Configuration](#configuration)
- [Development](#development)
- [Layout](#layout)
- [Milestones](#milestones)
- [License](#license)

## Features

- **Many models, one interface:** Anthropic, OpenAI and any OpenAI-compatible server (Ollama, vLLM, llama.cpp), with token, latency and cost reported on every answer.
- **Chat and question-answer:** saved, history-aware conversations with streaming, plus a stateless `/ask` endpoint.
- **Answers from your documents (RAG):** PDF, TXT, Markdown, Word and HTML files, private uploads and shared corpora with access grants, configurable embedding models and splitters, search by meaning, keywords or both (hybrid), and citations.
- **Accounts and roles:** admin-created accounts, Argon2 password hashing, JWT sessions, and `user`, `monitor` and `admin` roles.
- **Web app and API:** a Streamlit UI (Chat, Conversations, Documents, Ask, Monitoring, admin pages) on top of a documented FastAPI API with an OpenAPI contract test.
- **Observability:** health and readiness endpoints, a status page, Prometheus metrics, request ids, OpenTelemetry traces, and an optional Grafana stack with dashboards and alert rules.
- **Run it anywhere:** Docker Compose, YAML configuration, secrets in `.env`, and a keyless fake provider for trying everything without spending tokens.

The details and known limits are in [Features in detail](#features-in-detail); the step-by-step walk-throughs are under [Tutorials](#tutorials).

## Features in detail

- **Several providers behind one interface:** Anthropic, OpenAI, and any OpenAI-compatible server (Ollama, vLLM, llama.cpp, ...). Providers and models are declared in [config/providers.yaml](config/providers.yaml); a provider whose API key is missing is skipped, so you only need keys for the ones you use.
- **Login and accounts:** every endpoint except `/health`, `/health/ready` and `/auth/*` requires a bearer token. There is no self-registration: an admin bootstraps with `make create-admin` and then creates accounts through the admin API. Passwords are hashed with Argon2, sessions use short-lived JWT access tokens plus refresh tokens, accounts can be deactivated, and a new user must choose their own password before using anything else. Roles are `user`, `monitor` and `admin`.
- **Saved conversations:** `POST /chat` sends a message into a conversation (or starts a new one) and the model sees the earlier messages. Conversations and messages are stored in PostgreSQL per user, with provider, model, tokens, latency and cost on every reply, and nobody else can read, rename or delete them. List, read, rename and delete through `/conversations`. Streaming works here too.
- **Question-answer endpoint:** `POST /ask` answers a question with the provider and model you choose (or the default), optionally streaming the answer as server-sent events. Transient provider errors are retried with exponential backoff, and the API returns safe error messages without leaking provider internals.
- **Transparent usage:** every answer reports provider, model, token count, latency and estimated cost. Cost is `null` for models with no pricing configured.
- **Web UI:** a Streamlit app with sign-in, a forced password-change screen and these pages: **Chat** (saved conversations with a model picker, streaming, per-answer usage and optional document sources), **Conversations** (open, rename, delete), **Documents** (your uploads and the shared corpora you can read, with how each was indexed), **Ask** (one-off question-answer, nothing saved) **Monitoring** (for monitors and admins: a health summary and a link into the dashboards) and, for admins only, **Admin · Users**, **Admin · Corpora** and **Admin · System**.
- **RAG (answers from your documents):** upload PDF, TXT, Markdown, Word (`.docx`) or HTML files (private to you) or have an admin build shared corpora (from a folder or a list of web addresses, optionally refreshed on a schedule), then turn on documents in Chat or pass `use_rag` to `/chat`. Answers cite their passages. Search can rank by meaning, by keywords or by both merged (hybrid). Embedding models and text splitters are configurable and interchangeable, every chunk records which ones produced it, and retrieval is strictly scoped to what each user may read. See [docs/rag.md](docs/rag.md).
- **API foundation:** validated configuration (typos in YAML fail at startup), a PostgreSQL connection with Alembic migrations, and separate liveness (`/health`) and readiness (`/health/ready`) endpoints. Login needs the database.
- **Observability:** the **System** page and `GET /admin/status`, an optional token-protected `GET /metrics` (Prometheus format, with latency histograms), an `X-Request-ID` on every response, optional OpenTelemetry traces from the browser to the model call, a `monitor` role with a **Monitoring** page, and an optional Docker Compose `monitoring` profile (Prometheus, Tempo, Grafana, alert rules). See [docs/observability.md](docs/observability.md).
- **Docker Compose:** `docker compose up --build` starts PostgreSQL with pgvector, the API (migrations applied at start) and the web app. See [Run with Docker Compose](#run-with-docker-compose).
- **Documentation site, contract and end-to-end tests:** a MkDocs site built from [docs/](docs/index.md), a committed OpenAPI snapshot that a contract test checks, and an end-to-end test of sign-in, upload, chat with sources and saved history.
- **A keyless fake provider** that echoes your question, for trying the app, UI work and tests without spending tokens.

### Known limits

Deliberately simple for now: uploads are indexed while the request waits, similarity search is exact (no approximate vector index), and only text is read (PDF, TXT, Markdown, Word and HTML; no OCR for scanned pages). The API supports two modes side by side, and both are kept: question-answer (`/ask`, one stateless question and answer) and chat (`/chat`, stored conversations). The UI offers both.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python 3.13 and the dependencies for you)
- `make`
- Docker, to start the local PostgreSQL with `make db-up` (or bring your own PostgreSQL)
- An API key for at least one provider, unless you use the fake provider below

## Quickstart

```bash
git clone https://github.com/orqueda/aie-answerworks.git
cd aie-answerworks

cp .env.example .env      # then set JWT_SECRET and the API key(s) for the providers you use
make install              # uv sync in api/ and ui/
make test                 # no database, keys or network needed
```

Set `JWT_SECRET` in `.env` to a random string of at least 16 characters (`openssl rand -hex 32` works). Without it the API answers every login with 503.

To run the system you need the database and a first admin:

```bash
make db-up                # PostgreSQL + pgvector in Docker; prints the DATABASE_URL to use
make migrate              # creates the tables
make create-admin         # asks for the first admin's email and password
make run-api              # http://localhost:8000  (interactive docs at /docs)
make run-ui               # http://localhost:8501  (in a second terminal)
```

Open http://localhost:8501 and sign in with the admin account you just created. The UI finds the API at `http://127.0.0.1:8000`; set `API_BASE_URL` to point it elsewhere.

If something is already listening on port 5432, use another port: `make db-up DB_PORT=55432`, then put the `DATABASE_URL` it prints into `.env`. `make db-down` stops the database (data is kept); `make db-destroy` deletes the data.

#### Clean up the local run

Stop `make run-api` and `make run-ui` with Ctrl+C in their terminals, then:

```bash
make db-down              # stop the database, keeping its data
make db-destroy           # or delete the container and its data (you will need `make migrate` and `make create-admin` again)
make clean                # remove Python and tool caches
```

Local files you may want to remove too: `.env` (it holds your keys) and the virtual environments in `api/.venv` and `ui/.venv`. Pass the same `DB_PORT`/`DB_CONTAINER` values to `db-down` and `db-destroy` if you overrode them in `db-up`.

### Run with Docker Compose

The same system without installing Python or `uv` on the host:

```bash
cp .env.example .env                 # set JWT_SECRET and the provider keys you use
docker compose up --build -d
docker compose run --rm api python -m scripts.create_admin
```

Open http://localhost:8501 (web app) or http://localhost:8000/docs (API). Migrations run when the API starts, the database lives in a Docker volume, and `config/` is mounted so YAML edits apply after `docker compose restart api`. Ports, config directory and database credentials can be changed with variables; see [docs/deployment.md](docs/deployment.md). Corpora with `refresh_minutes` are refreshed by the optional scheduler service: `docker compose --profile scheduler up -d`.

#### Clean up the Docker Compose run

Stop the containers, and remove their data and images if you no longer need them:

```bash
docker compose down                # stop everything and keep the data
docker compose down -v             # stop everything and delete the data
docker compose down -v --rmi local # also remove the images built for this project
docker builder prune               # optional: clear the build cache
```

## Tutorials

Step-by-step walk-throughs you can run with a terminal and no provider key (the keyless fake provider is used unless a tutorial says otherwise). Start with the [Quickstart](#quickstart) above, then pick one:

| Tutorial | You will |
|---|---|
| [Run the whole system](docs/tutorials/whole-system.md) | Sign in, change a password and use the admin API, with or without provider keys |
| [Saved conversations (API)](docs/tutorials/conversations-api.md) | Chat, stream, switch models and see that conversations are private |
| [The web app](docs/tutorials/web-app.md) | Use Chat, Conversations, Ask and the admin pages |
| [Your documents (RAG)](docs/tutorials/documents-rag.md) | Upload, index two ways, compare retrieval, share a corpus and refresh it on a schedule |
| [Hybrid search](docs/tutorials/hybrid-search.md) | Index a sample document set, search it by meaning, by keywords and both, compare the modes with a local model and try Milvus for BM25 |
| [Observability](docs/tutorials/observability.md) | Follow a request by id, read metrics and traces, give someone monitor access, open the dashboards |

The commands read the accounts from shell variables; see [Credentials used in the tutorials](docs/tutorials/index.md#credentials-used-in-the-tutorials) and [Adding users](docs/tutorials/index.md#adding-users-admin).

## API access in short

Every endpoint except `/health`, `/health/ready` and `/auth/*` needs a bearer token, and the role decides the rest: `user` (own conversations and documents), `monitor` (plus `/monitoring/*`) and `admin` (plus `/admin/*`). `GET /metrics` uses its own `METRICS_TOKEN`. The full route matrix is in [docs/api/authorization.md](docs/api/authorization.md), the endpoints are described in [docs/api/overview.md](docs/api/overview.md) and [api/README.md](api/README.md), and the interactive docs are at `/docs` on a running API.

### The standalone demo page

[ui/demo_page.py](ui/demo_page.py) is a minimal separate UI for `/ask`, kept as originally written. It predates login and sends no token, so the API now answers it with 401 and it can't be used against this API as is. Use the main app instead.

## Configuration

| File | What it controls |
|---|---|
| [config/providers.yaml](config/providers.yaml) | Providers, their models, optional per-model pricing (USD per 1M tokens), timeouts, retries and the default provider |
| [config/app.yaml](config/app.yaml) | App name and environment, CORS origins, auth token lifetimes, how many past messages chat sends to the model, upload limit |
| [config/rag.yaml](config/rag.yaml) | Named embedding models and text-splitting strategies (with defaults), retrieval settings and accepted file types |
| [config/corpora.yaml](config/corpora.yaml) | Shared corpora to ingest from a folder or a list of web addresses with `make ingest`, each optionally refreshed every `refresh_minutes` by the scheduler |
| `.env` | Secrets and deployment values only: provider API keys, `DATABASE_URL`, `JWT_SECRET` (at least 16 characters), and optionally `BOOTSTRAP_ADMIN_EMAIL`/`BOOTSTRAP_ADMIN_PASSWORD` for `make create-admin` and `METRICS_TOKEN` to turn on `/metrics`. Never committed |

All YAML is validated at startup, so a typo or a broken reference fails loudly instead of silently misbehaving. Set `ANSWERWORKS_CONFIG_DIR` to use a different config directory.

To add a model, add an entry under its provider in `providers.yaml`. To try another embedding model or splitting strategy, add an entry to `embedding_models` or `chunking_strategies` in `rag.yaml`; documents can be indexed with several (see [docs/rag.md](docs/rag.md)). To add a different kind of backend, see [api/README.md](api/README.md).

## Development

```bash
make test        # API + UI test suites (85% coverage gate; both currently at 100%)
make lint        # ruff
make format      # ruff --fix and format
make test-e2e    # end-to-end flow against running services (see docs/testing.md)
make openapi     # rewrite docs/openapi.json after an intended API change
```

Install the hooks with `pre-commit install` to run ruff and mypy before each commit. Build the documentation site with `cd api && uv run --with mkdocs-material mkdocs build -f ../mkdocs.yml` (output in `site/`); more in [docs/contributing.md](docs/contributing.md).

Tests never reach a real provider; adapters are tested against mocked HTTP. Automatic CI runs are deliberately disabled for now; the workflows in `.github/workflows/` can be started manually from the Actions tab.

## Layout

| Path | Purpose |
|---|---|
| `api/` | FastAPI backend and its tests; see [api/README.md](api/README.md) |
| `ui/` | Streamlit frontend and its tests; see [ui/README.md](ui/README.md) |
| `config/` | Non-secret YAML configuration |
| `docs/` | Documentation site sources (`mkdocs.yml`): architecture, configuration, deployment, observability, tutorials, API, RAG, UI, data model, admin guide, testing, contributing; plus `openapi.json` |
| `docker-compose.yml`, `api/Dockerfile`, `ui/Dockerfile` | Run the database, API and web app in containers |
| `tests_e2e/` | End-to-end test and its keyless config |
| `Makefile` | Install, run, test, lint, migrate, create-admin, ingest and local-database commands |

`api/` and `ui/` are separate uv projects with their own environments, which is why `make install` syncs both.

## Milestones

| Step | Scope | Status |
|---|---|---|
| 1 | Skeleton: configs, Makefile, two packages, CI stubs | Done |
| 2 | API core: validated config, PostgreSQL, migrations, health | Done |
| 3 | Provider layer: Anthropic, OpenAI, local and fake providers | Done |
| 4 | Auth and users: login, JWT, roles, admin-created accounts | Done |
| 5 | Conversations and chat: persistence and streaming (API) | Done |
| 6 | UI: chat, conversations, question-answer and admin users pages | Done |
| 7 | RAG: documents, shared corpora, configurable embedding models and splitters, retrieval with citations | Done |
| 8 | Docker Compose, docs site, contract and end-to-end tests | Done |
| 9 | Liveness/readiness and system status, Word and HTML parsers, web-address sources, scheduled corpus refresh | Done |

## License

Released under the [MIT License](LICENSE).
