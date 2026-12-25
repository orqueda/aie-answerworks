"""Ranking metrics for one question.

`relevant` lists, for each retrieved chunk in rank order, the indexes of the evidence passages it
supports (empty when it supports none). Recall counts evidence passages found, so a question with
two supporting passages needs both. nDCG assumes as many relevant chunks as passages, which makes
it a lower bound when several chunks cover one passage.
"""

import math
from collections.abc import Sequence


def first_relevant_rank(relevant: Sequence[Sequence[int]]) -> int | None:
    """1-based rank of the first relevant chunk, None when there is none."""
    for rank, found in enumerate(relevant, 1):
        if found:
            return rank
    return None


def hit_rate(relevant: Sequence[Sequence[int]], k: int) -> float:
    return 1.0 if any(relevant[:k]) else 0.0


def reciprocal_rank(relevant: Sequence[Sequence[int]], k: int) -> float:
    rank = first_relevant_rank(relevant[:k])
    return 0.0 if rank is None else 1.0 / rank


def recall(relevant: Sequence[Sequence[int]], k: int, evidence_count: int) -> float:
    covered = {index for found in relevant[:k] for index in found}
    return len(covered) / evidence_count


def ndcg(relevant: Sequence[Sequence[int]], k: int, evidence_count: int) -> float:
    gains = [1.0 if found else 0.0 for found in relevant[:k]]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, evidence_count) + 1))
    return dcg / ideal


def document_hit_rate(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    return 1.0 if any(name in gold for name in retrieved[:k]) else 0.0


def document_recall(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    return len(gold & set(retrieved[:k])) / len(gold)


def question_metrics(
    relevant: Sequence[Sequence[int]],
    retrieved_documents: Sequence[str],
    gold_documents: set[str],
    evidence_count: int,
    ks: Sequence[int],
) -> dict[str, float]:
    """Every metric for one question, keyed like `recall@5`."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"hit@{k}"] = hit_rate(relevant, k)
        out[f"recall@{k}"] = recall(relevant, k, evidence_count)
        out[f"mrr@{k}"] = reciprocal_rank(relevant, k)
        out[f"ndcg@{k}"] = ndcg(relevant, k, evidence_count)
        out[f"doc_hit@{k}"] = document_hit_rate(retrieved_documents, gold_documents, k)
        out[f"doc_recall@{k}"] = document_recall(retrieved_documents, gold_documents, k)
    return out
