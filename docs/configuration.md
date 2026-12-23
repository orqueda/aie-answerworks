# Configuration

Non-secret settings live in YAML under `config/`; secrets live in `.env`. Everything is validated once at startup, so a typo, an unknown key or a broken reference stops the API with a clear message instead of misbehaving later.

| File | Content |
|---|---|
| `config/providers.yaml` | Providers and their models, optional prices (USD per 1M tokens), request timeouts and retries, the default provider and model |
| `config/app.yaml` | App name and environment, CORS origins, token lifetimes, how many past messages chat sends, the upload limit |
| `config/rag.yaml` | Named embedding models and splitting strategies with defaults, `top_k`, `min_score`, the search mode and fusion settings, the vector store and accepted file types |
| `config/monitoring.yaml` | Optional. Whether spans are exported over OTLP, where to, how much to sample, and the service names. Without the file tracing is off |
| `config/corpora.yaml` | Shared corpora filled from a folder or a list of web addresses with `make ingest`, optionally refreshed on a schedule |

## Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `JWT_SECRET` | API | At least 16 characters. Without it every login answers 503 |
| `DATABASE_URL` | API | SQLAlchemy URL of the PostgreSQL database |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `LOCAL_LLM_API_KEY` | API | Keys named by `api_key_env` in `providers.yaml` |
| `ANTHROPIC_WORKSPACE_ID` | API | Only for Anthropic keys that are not scoped to a workspace |
| `BOOTSTRAP_ADMIN_EMAIL`, `BOOTSTRAP_ADMIN_PASSWORD` | `create-admin` | Non-interactive first admin |
| `METRICS_TOKEN` | API | Turns on `GET /metrics` (bearer token). Empty keeps it off |
| `OTEL_EXPORTER_OTLP_HEADERS` | API, scheduler | Optional headers for the trace exporter, for example `Authorization=Bearer <token>`. Used only when tracing is enabled |
| `TRACING_ENABLED`, `OTLP_ENDPOINT` | API, scheduler, web app | Export spans (`true`) to an OTLP/HTTP endpoint. Override `config/monitoring.yaml` for the API and scheduler; the web app reads only these. Off by default |
| `MONITORING_JWT_SECRET` | API, Compose `monitoring` profile | Signs the dashboard links and the identity the API passes to Grafana. At least 16 characters, different from `JWT_SECRET`. Empty keeps the dashboard sign-in off, and Grafana refuses to start without it |
| `API_PUBLIC_URL`, `GRAFANA_URL` | API, Compose `monitoring` profile | The address browsers use for the API (default `http://localhost:8000`; it also becomes Grafana's root URL) and where the API reaches Grafana (default `http://localhost:3000`; Compose sets `http://grafana:3000`) |
| `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD` | Compose `monitoring` profile | Grafana's own administrator login (default password `admin`: change it) |
| `VLLM_METRICS_TARGET`, `GPU_EXPORTER_TARGET` | Compose `monitoring` profile | Where Prometheus scrapes the model server and the host GPU exporter (`host:port`) |
| `GRAFANA_PORT`, `PROMETHEUS_PORT`, `OTLP_PORT`, `OTLP_GRPC_PORT`, `PROMETHEUS_RETENTION` | Compose `monitoring` profile | Host ports (all on 127.0.0.1) and metric retention (default `15d`) |
| `MILVUS_URI`, `MILVUS_TOKEN` | API, scheduler, `milvus_sync` | Address of the Milvus server (default `http://localhost:19530`) and an optional token. Used only when `vector_store.type` is `milvus` in `rag.yaml` |
| `LOG_LEVEL` | API, scheduler | Application log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). Empty uses the default |
| `ANSWERWORKS_CONFIG_DIR` | API | Use another config directory |
| `API_BASE_URL` | Web app | Where the API is (default `http://127.0.0.1:8000`) |

Real environment variables win over `.env`. `.env` is never committed.

## Corpora

Each entry of `corpora.yaml` names a corpus and where its documents come from:

```yaml
corpora:
  - name: company-handbook
    source: { type: filesystem, path: ./data/handbook }   # every supported file, recursively
  - name: product-docs
    description: Public product pages
    public: true
    source:
      type: url
      urls:
        - https://example.com/docs/getting-started.html
        - https://example.com/docs/faq
    refresh_minutes: 1440          # optional: re-ingest daily with `python -m scripts.scheduler`
```

`url` addresses must be `http` or `https`; only the listed addresses are fetched. Without `refresh_minutes` a corpus is ingested only when asked (`make ingest`, or the Corpora page). `rag.yaml`'s `supported_formats` decides which file types are read (PDF, TXT, Markdown, DOCX, HTML by default). See [RAG](rag.md#sources-and-scheduled-refresh).

## Common changes

- **Add a model:** add an entry under its provider in `providers.yaml`.
- **Use another default:** set `default_provider` and the provider's `default_model`.
- **Try another embedding model or splitter:** add it to `embedding_models` or `chunking_strategies` in `rag.yaml`. See [RAG](rag.md).
- **Let a browser app call the API:** list its origin under `cors.allow_origins` in `app.yaml` (for example `http://localhost:8501`: scheme, host and optional port, no path, no `*`). Only those origins receive CORS headers, credentials are not allowed (the API uses a bearer token), and an empty list adds none. The bundled UI calls the API from its server, so it does not need an entry.
- **Change a token lifetime:** `auth.access_token_ttl_minutes` and `auth.refresh_token_ttl_days` in `app.yaml`.
