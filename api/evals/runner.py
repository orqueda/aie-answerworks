"""Run one variant over a dataset and score it.

Steps: make sure the dataset's documents are indexed the way the variant says, search each
question through the API, map every hit to the evidence it supports, compute the metrics, and
return a report. Retrieval results are cached by content, so repeating a run (or running a
variant that only differs in how it is scored) makes no search or embedding call.
"""

import hashlib
import json
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals import metrics, overlap
from evals.client import EvalClient
from evals.dataset import Dataset, Question
from evals.stats import bootstrap_ci, percentile
from evals.variant import FREE_PROVIDERS, Variant

REPORT_VERSION = 1


class HostedCallRefused(RuntimeError):
    pass


def corpus_name(dataset: Dataset) -> str:
    return f"eval-{dataset.card.id}-{dataset.version[:8]}"[:100]


def resolve(client: EvalClient, variant: Variant) -> tuple[str, str, str]:
    """The embedding name, its provider and the chunking name the variant will use."""
    options = client.options()
    embedding = variant.embedding or options["default_embedding"]
    chunking = variant.chunking or options["default_chunking"]
    providers = {m["name"]: m["provider"] for m in options["embedding_models"]}
    if embedding not in providers:
        raise ValueError(f"unknown embedding model {embedding!r}")
    if chunking not in {c["name"] for c in options["chunking_strategies"]}:
        raise ValueError(f"unknown chunking strategy {chunking!r}")
    return embedding, providers[embedding], chunking


def prepare(
    client: EvalClient, dataset: Dataset, embedding: str, chunking: str
) -> tuple[str, dict[str, str]]:
    """Create the dataset's corpus, upload what is missing and index it. Returns ids by file."""
    name = corpus_name(dataset)
    corpus = next((c for c in client.corpora() if c["name"] == name), None)
    if corpus is None:
        corpus = client.create_corpus(name, f"Evaluation dataset {dataset.card.id}")
    corpus_id = str(corpus["id"])
    # The corpus stays private: only the account running the evaluation is granted it.
    me = str(client.me()["id"])
    if me not in client.granted(corpus_id):
        client.grant(corpus_id, me)
    existing = {d["filename"]: d for d in client.documents(corpus_id)}
    ids: dict[str, str] = {}
    for filename, data in dataset.documents.items():
        document = existing.get(filename)
        if document is None:
            document = client.upload(corpus_id, filename, data, embedding, chunking)
        elif not any(
            i["embedding_name"] == embedding and i["chunking_name"] == chunking
            for i in document["indexes"]
        ):
            document = client.index(document["id"], embedding, chunking)
        ids[filename] = str(document["id"])
    return corpus_id, ids


def chunk_texts(
    client: EvalClient, document_ids: dict[str, str], embedding: str, chunking: str
) -> dict[str, str]:
    """Full text of every chunk of the index being evaluated, by chunk id."""
    texts: dict[str, str] = {}
    for document_id in document_ids.values():
        for chunk in client.chunks(document_id):
            if chunk["embedding_name"] == embedding and chunk["chunking_name"] == chunking:
                texts[str(chunk["id"])] = chunk["text"]
    return texts


def cache_key(dataset: Dataset, variant: Variant, embedding: str, chunking: str, qid: str) -> str:
    fields = {**variant.cache_fields(), "embedding": embedding, "chunking": chunking}
    raw = json.dumps([dataset.version, qid, fields], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


class SearchCache:
    """Search responses on disk, one file per (dataset, question, retrieval settings)."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        if self.root is None or not (self.root / f"{key}.json").exists():
            return None
        self.hits += 1
        result: dict[str, Any] = json.loads((self.root / f"{key}.json").read_text())
        return result

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.misses += 1
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / f"{key}.json").write_text(json.dumps(value))


def score(
    question: Question,
    response: dict[str, Any],
    texts: dict[str, str],
    ks: list[int],
) -> dict[str, Any]:
    evidence = [(e.document, overlap.shingles(e.text)) for e in question.evidence]
    relevant: list[list[int]] = []
    hits: list[dict[str, Any]] = []
    for hit in response["hits"]:
        # An unknown chunk (the index changed since the search was cached) never counts as a hit.
        chunk = overlap.shingles(texts.get(str(hit["chunk_id"]), ""))
        found = [
            index
            for index, (document, passage) in enumerate(evidence)
            if document == hit["filename"] and overlap.is_relevant(chunk, passage)
        ]
        relevant.append(found)
        hits.append(
            {
                "chunk_id": hit["chunk_id"],
                "filename": hit["filename"],
                "score": hit["score"],
                "matched_by": hit["matched_by"],
                "supports": found,
            }
        )
    gold = {e.document for e in question.evidence}
    values = metrics.question_metrics(
        relevant, [h["filename"] for h in hits], gold, len(evidence), ks
    )
    return {
        "id": question.id,
        "slice": question.slice,
        "first_relevant_rank": metrics.first_relevant_rank(relevant),
        "metrics": values,
        "hits": hits,
    }


def summarize(results: list[dict[str, Any]], latencies: list[float]) -> dict[str, Any]:
    """Mean and 95% interval of every metric, overall and per slice, plus latency."""

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        names = sorted(rows[0]["metrics"]) if rows else []
        out: dict[str, Any] = {"questions": len(rows)}
        for name in names:
            mean, low, high = bootstrap_ci([r["metrics"][name] for r in rows])
            out[name] = {"mean": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}
        return out

    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_slice[row["slice"]].append(row)
    return {
        "overall": aggregate(results),
        "slices": {name: aggregate(rows) for name, rows in sorted(by_slice.items())},
        "latency_ms": {
            "p50": round(percentile(latencies, 0.5), 1),
            "p95": round(percentile(latencies, 0.95), 1),
        },
    }


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def run(
    client: EvalClient,
    dataset: Dataset,
    variant: Variant,
    cache_dir: Path | None = None,
    allow_hosted: bool = False,
    limit: int | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """Evaluate `variant`; `limit` keeps only the first questions (a smoke test)."""
    embedding, provider, chunking = resolve(client, variant)
    if provider not in FREE_PROVIDERS and not allow_hosted:
        raise HostedCallRefused(
            f"embedding model {embedding!r} uses the hosted provider {provider!r}; "
            "pass allow_hosted (--allow-hosted) to spend money on it"
        )
    questions = dataset.retrieval_questions[:limit]
    log(f"preparing corpus for {len(dataset.documents)} documents")
    corpus_id, document_ids = prepare(client, dataset, embedding, chunking)
    texts = chunk_texts(client, document_ids, embedding, chunking)
    cache = SearchCache(cache_dir)
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for question in questions:
        key = cache_key(dataset, variant, embedding, chunking, question.id)
        cached = cache.get(key)
        if cached is None:
            started = time.perf_counter()
            response = client.search(
                {
                    "query": question.question,
                    "embedding": embedding,
                    "chunking": chunking,
                    "mode": variant.mode,
                    "top_k": variant.top_k,
                    "corpus_ids": [corpus_id],
                }
            )
            cached = {"response": response, "ms": (time.perf_counter() - started) * 1000}
            cache.put(key, cached)
        latencies.append(cached["ms"])
        results.append(score(question, cached["response"], texts, variant.ks))
    log(f"{len(results)} questions scored ({cache.hits} from cache, {cache.misses} searched)")
    return {
        "report_version": REPORT_VERSION,
        "commit": git_commit(),
        "dataset": {"id": dataset.card.id, "version": dataset.version},
        "variant": {"name": variant.name, **variant.cache_fields(), "ks": variant.ks},
        "resolved": {"embedding": embedding, "provider": provider, "chunking": chunking},
        "unanswerable_skipped": len(dataset.questions) - len(dataset.retrieval_questions),
        "cache": {"hits": cache.hits, "searches": cache.misses},
        "summary": summarize(results, latencies),
        "questions": results,
    }
