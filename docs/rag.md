# Retrieval-augmented generation (RAG)

With documents turned on, a chat message is answered from passages found in files you uploaded and in shared corpora you may read. The passages are placed in front of your question, and the answer lists them as sources.

## The pipeline

```
file -> parse -> split into chunks -> embed each chunk -> store -> (later) embed the question -> nearest chunks
```

1. **Parse.** PDF, TXT, Markdown, Word (`.docx`) and HTML (`.html`, `.htm`) are turned into plain text. Anything else is refused with a message. HTML keeps the visible text and its title, and drops scripts, styles and markup. Word keeps paragraphs and table text. Files must be UTF-8 when they are text. The text is stored with the document so it can be indexed again without the original file.
2. **Split.** The text is cut into chunks by the chosen *splitting strategy*.
3. **Embed.** Every chunk is turned into a vector by the chosen *embedding model*.
4. **Store.** Chunks and vectors go into the `chunks` table (pgvector), together with a record of how they were made. With the Milvus option the vectors are also indexed there (see [Vector store](#vector-store)).
5. **Retrieve.** By default the question is embedded with the same model and the closest chunks by cosine similarity are returned, restricted to the documents the user may read. See [Search modes](#search-modes) for keyword and hybrid search.

## Several embedding models and splitting strategies

Both are named entries in `config/rag.yaml`, and you can define as many as you like.

```yaml
embedding_models:
  openai-small: { provider: openai, model: text-embedding-3-small, dimensions: 1536 }
  openai-large: { provider: openai, model: text-embedding-3-large, dimensions: 3072 }
  local-nomic:  { provider: local,  model: nomic-embed-text,       dimensions: 768 }
default_embedding: openai-small

chunking_strategies:
  recursive: { method: recursive, size: 800,  overlap: 120 }
  paragraph: { method: paragraph, size: 1200, overlap: 0 }
  sentence:  { method: sentence,  size: 500,  overlap: 100 }
  fixed:     { method: fixed,     size: 1000, overlap: 200 }
default_chunking: recursive
```

- `provider` names a provider in `providers.yaml` that can create embeddings (`openai`, `openai_compatible`, `fake`). Anthropic cannot, and the configuration is rejected at startup if you point at it. A provider that is disabled or has no key is simply unavailable: its models show as unavailable and using one answers 503.
- `dimensions` is the length of the vectors the model returns. A model that returns another length is refused instead of storing mismatched vectors.
- `size` and `overlap` are in characters, and `overlap` must be smaller than `size`.

| Method | How it cuts |
|---|---|
| `fixed` | A sliding window of `size` characters that advances by `size - overlap`. Fast and predictable, but cuts mid-word. |
| `recursive` | Prefers paragraph breaks, then lines, sentences and words, so pieces stay as whole as possible, then packs them up to `size`. A good default. |
| `paragraph` | One unit per blank-line separated paragraph, packed up to `size`. An oversized paragraph is split recursively. |
| `sentence` | One unit per sentence, packed up to `size`. Overlap repeats the last sentences of the previous chunk. |

Every chunk is at most `size` characters. With overlap, the next chunk starts with the trailing units of the previous one that fit in `overlap` characters.

## What is recorded about each chunk

Each row in `chunks` stores how it was produced:

| Column | Meaning |
|---|---|
| `embedding_name`, `embedding_provider`, `embedding_model`, `embedding_dimensions` | Which embedding model made the vector |
| `embedding_document_prefix` | Text put in front of the passage before it was embedded (empty for most models) |
| `chunking_name`, `chunking_method`, `chunk_size`, `chunk_overlap` | Which strategy cut the text |
| `chunk_index` | Position of the chunk in the document, for the index it belongs to |

The values are copied, not referenced, so the record stays true even after `rag.yaml` changes. You can see them in the Documents page ("How it was indexed", "Show chunks"), in `GET /documents/{id}` (per index, with a chunk count) and in `GET /documents/{id}/chunks`. Answers list the index behind each source.

**Why it matters.** Vectors from different models, and even from different dimensions, cannot be compared. Retrieval therefore only looks at chunks whose model identity (provider, model, dimensions) and splitting parameters equal those of the index you ask for. The *names* are labels: renaming an entry does not orphan its chunks, but changing its model, dimensions, method, size or overlap does. After such a change the old chunks no longer match; index the document again (`POST /documents/{id}/index`, or the Documents page) to create chunks for the new settings. Chunks made earlier stay until the document is deleted or re-ingested with changed text.

A document can have several indexes at once, for example `openai-small / recursive` and `openai-large / sentence`, so you can compare how each setup retrieves.

## Who can read what

A document is eligible for a user when it is ready and either belongs to that user, or belongs to a corpus that is public or has been granted to that user. This rule lives in one place (`app/services/rag/retriever.py`) and every search, source list and history lookup goes through it.

- Uploads are private by default. Nobody else, including administrators, can list, read, search, change or delete them; they answer 404.
- Corpora are shared collections managed by administrators: members are chosen with explicit grants, or the corpus is made public. Administrators also need a grant (or the public flag) for a corpus to be searched on their own behalf.
- Revoking a grant, or clearing the public flag, takes effect on the very next request. Sources already stored with an old answer disappear from the history when the reader can no longer see them.

See [Documents and corpora](api/documents.md) for the endpoints.

## Search modes

A search can rank passages three ways. The mode comes from `retrieval.mode` in `config/rag.yaml` (`dense` by default) and a request can override it with `mode` (`/rag/search`) or `retrieval_mode` (`/chat`).

| Mode | Ranking |
|---|---|
| `dense` | Cosine similarity between the embedded question and each passage. `retrieval.min_score` drops weak matches |
| `lexical` | PostgreSQL full-text search on the words of the question: a passage matches when it contains any of them and ranks higher the more it contains. The question is not embedded. Words are not weighted by how rare they are |
| `hybrid` | The dense and lexical rankings (each limited to `retrieval.candidates` passages) merged by reciprocal rank fusion: a passage scores the sum of `weight / (rrf_k + rank)` over the rankings that returned it |

Each hit lists `matched_by` (`dense`, `lexical` or both). Scores are only comparable within one mode. All three modes apply the same access rule, so revoking a grant takes effect on the next request in every mode. Keyword and hybrid search use a full-text index created by the migration (`english` configuration); another `text_search_config` works but is not indexed. The search store is behind the `VectorStore` interface (`search` for the dense ranking, `search_text` for the lexical one).

Some embedding models expect a short prefix in front of questions and passages (for example `search_query: ` and `search_document: `). Set `query_prefix` and `document_prefix` on the model in `rag.yaml`; the API adds them. The document prefix is stored on each chunk and is part of the index identity, so changing it means indexing again, while the query prefix applies only when searching. For a walk-through, see [Hybrid search](tutorials/hybrid-search.md).

## Vector store

`vector_store.type` in `config/rag.yaml` picks where searches run:

| Type | What it is | Keyword ranking |
|---|---|---|
| `pgvector` (default) | Vectors and chunks in PostgreSQL. Nothing else to run | PostgreSQL full-text search: words are matched, but not weighted by how rare they are |
| `milvus` | A Milvus server holds a search index (a dense vector and a BM25 index per chunk, with the owner and corpus used to filter). PostgreSQL still holds every chunk with its text and vector | BM25: rare words count for more, with stemming and stop words (`analyzer: english`) |

Both sit behind the same `VectorStore` interface, so the endpoints, access rule, citations and tutorials do not change. With Milvus:

- **One collection per index** (embedding model, document prefix and splitter), created the first time documents are indexed with it. Names are `<collection_prefix>_<hash>`.
- **The access rule is checked twice.** The search filter is built from the user's own id and the corpora they may read (read from PostgreSQL at request time), and every returned chunk is loaded from PostgreSQL and checked against the same rule, so a revoked grant or a deleted document stops appearing on the next request.
- **Consistency.** Milvus is not part of the PostgreSQL transaction. New vectors are inserted before the commit (a failure leaves unused vectors that searches ignore) and vectors of deleted chunks are removed after the commit (a rollback loses nothing). If the two drift apart, for example after restoring a backup, run `cd api && uv run python -m scripts.milvus_sync` to copy every chunk into Milvus and `--prune` to delete vectors that have no chunk.
- **Switching on.** Start a server (`docker compose --profile milvus up -d milvus`, see [Deployment](deployment.md)), set `MILVUS_URI`, change `vector_store.type`, restart the API, then run `milvus_sync` once for documents that were indexed before.
- **Readiness.** `/health/ready` gains a `vector_store` check. When Milvus is down, search answers 503 with a generic message and the rest of the API keeps working.

## Using it in chat

`POST /chat` accepts `use_rag: true`, optionally `embedding`, `chunking`, `retrieval_mode` and `corpus_ids`. The model receives the question preceded by numbered excerpts and is asked to cite them as `[1]`, `[2]`. The stored user message stays your original question. Each answer returns `citations` (filename, passage, score, which rankings found it, and the embedding model and strategy of the index). When nothing relevant is found, the question is sent unchanged. Retrieval failures (unknown model, unavailable embedding provider) are reported before the language model is called and nothing is stored.

`POST /rag/search` runs only the retrieval step, without a language model, which is useful for comparing indexes.

## Sources and scheduled refresh

A shared corpus can be filled from a *source* declared in `config/corpora.yaml`:

| Type | Reads | Notes |
|---|---|---|
| `filesystem` | Every supported file under a folder, recursively | The folder must exist where the API (or `make ingest`) runs. In a container, mount it |
| `url` | A fixed list of `http` or `https` addresses | Pages, PDFs and Word files. Only the listed addresses are fetched (never an address a user typed), at most 20 MB each, with a 20 second timeout and 3 redirects. A page is named `host/path.html` |

Each address or file is handled on its own: one that cannot be read is recorded as `failed` with the reason and the rest continue. A document that was indexed before and cannot be fetched right now (the site is down) stays as it was and stays searchable.

**Unchanged documents cost nothing.** Ingesting again compares the new text with the stored text. If it is the same and the document already has an index for the chosen embedding model and splitter, nothing is embedded. Changed text replaces all of the document's indexes, so re-index the other models afterwards.

**Scheduled refresh.** Give a corpus `refresh_minutes` and run the scheduler, which re-ingests it with the default embedding model and splitter whenever that many minutes have passed since its last ingestion (manual or scheduled):

```bash
cd api && uv run python -m scripts.scheduler          # keeps running, checks every minute
cd api && uv run python -m scripts.scheduler --once   # one pass, for cron
```

With Docker Compose: `docker compose --profile scheduler up -d`. Run one scheduler per database. Every corpus records when it was last ingested and what went wrong (`last_ingested_at`, `last_ingest_error`); the [system status](observability.md) flags a scheduled corpus that has gone more than twice its interval without a run.

## Limits and notes

- Uploads are processed while the request waits. The size limit is `limits.max_upload_mb` in `config/app.yaml`.
- Similarity is exact (a scan of the matching chunks), not approximate. There is no vector index yet, because vectors of different sizes share one column.
- The fake provider's embeddings are a hashed bag of words: they find passages that share words with the question. They are for demos and tests; real embedding models also match meaning.
- The first `ingest` of a corpus creates the corpus from `config/corpora.yaml`; later runs update it.
- Only text is read: images inside PDFs and Word files, scanned pages without a text layer and content that a web page builds with JavaScript are not.
- The splitting methods are the four named in `rag.yaml`: `fixed`, `recursive`, `paragraph` and `sentence`.
