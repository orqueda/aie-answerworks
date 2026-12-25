# Retrieval evaluation

The `evals` package (in `api/evals`) measures how well retrieval finds the passages that answer a question. It is a client of the running API: it creates a private corpus, uploads a dataset's documents, searches through `/rag/search` with the settings of a *variant*, and scores the ranked hits. It does not call any model itself, so a run costs only what the chosen embedding model costs.

It is a manual tool (`make eval`), separate from `make test`. The tests run the same code against the built-in fake provider and a tiny synthetic dataset.

## Dataset format

A dataset is a folder:

```text
my-dataset/
  dataset.json      id, title, source, license, labeling notes
  questions.jsonl   one question per line
  documents/        the files to upload
```

A line of `questions.jsonl`:

```json
{"id": "q1", "question": "Where do penguins live?", "slice": "facts", "answerable": true,
 "reference_answer": "In Antarctica.",
 "evidence": [{"document": "penguins.txt", "text": "Penguins live in Antarctica and eat fish."}]}
```

Evidence is text copied from the source, not chunk ids. A retrieved chunk counts as relevant when it shares enough runs of five words with an evidence passage (at least half of either side), so the same labels work for any chunking strategy or embedding model. Unanswerable questions (`"answerable": false`, no evidence) are counted and skipped by the retrieval metrics. `slice` names a group of questions that is also reported separately.

`python -m evals build-demo --source PATH --out DIR` converts the sample documents and question and answer pairs of a public search sample app (files read from a local clone, nothing of that project is run or called). Each reference answer cites pages such as `[file.pdf#page=7]`; the text of those pages becomes the evidence.

## Variants

A variant is a YAML file with the settings to test:

```yaml
name: hybrid
embedding: local-nomic   # a name from rag.yaml; the default when omitted
chunking: recursive
mode: hybrid             # dense, lexical or hybrid
top_k: 10
ks: [1, 3, 5, 10]        # cutoffs to report (each at most top_k)
```

Examples are in `api/evals/variants/`. Documents are indexed once per embedding and chunking pair and reused by later runs.

## Running

```bash
export EVAL_EMAIL=admin@example.com EVAL_PASSWORD=...   # an administrator
cd api
uv run python -m evals build-demo --source ~/path/to/sample-app --out ../datasets/demo
uv run python -m evals run --dataset ../datasets/demo --variant evals/variants/dense.yaml --limit 5
uv run python -m evals compare eval-reports/demo--dense.json eval-reports/demo--hybrid.json
```

`--limit N` evaluates only the first N questions: use it to check that the whole path works. Embedding models served by a hosted provider are refused unless `--allow-hosted` is given; models of the `local` and `fake` providers run without that flag. Search responses are cached in `eval-reports/cache` by dataset version, question and retrieval settings, so repeating a run makes no search call (`--no-cache` disables it).

## Metrics

For each question, at each cutoff k: `hit@k` (any relevant chunk), `recall@k` (share of the evidence passages found), `mrr@k`, `ndcg@k`, and `doc_hit@k` and `doc_recall@k` at the level of whole documents. nDCG assumes as many relevant chunks as evidence passages, so it is a lower bound when several chunks cover one passage.

A report is a JSON file with the commit, dataset version, variant, per-question hits and metrics, and the mean of each metric with a 95% bootstrap interval, overall and per slice, plus search latency. `compare` prints the paired difference of two reports on the questions they share; a difference whose interval includes zero is inconclusive. Small datasets give wide intervals, so treat gaps smaller than the interval as noise.
