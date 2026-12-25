"""Decide which retrieved chunks count as relevant, independently of how the text was split.

A chunk is relevant to an evidence passage when they share enough word runs. The score is the
larger of two fractions: how much of the chunk lies inside the evidence, and how much of the
evidence lies inside the chunk. The first handles chunks smaller than the passage, the second
passages smaller than the chunk.
"""

import re

SHINGLE = 5  # words per run
THRESHOLD = 0.5

_WORD = re.compile(r"\w+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def shingles(text: str, size: int = SHINGLE) -> set[tuple[str, ...]]:
    tokens = words(text)
    if not tokens:
        return set()
    if len(tokens) <= size:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def overlap(chunk: set[tuple[str, ...]], evidence: set[tuple[str, ...]]) -> float:
    """Shared runs as a fraction of the smaller side's own runs, 0 when either is empty."""
    if not chunk or not evidence:
        return 0.0
    shared = len(chunk & evidence)
    return max(shared / len(chunk), shared / len(evidence))


def is_relevant(
    chunk: set[tuple[str, ...]], evidence: set[tuple[str, ...]], threshold: float = THRESHOLD
) -> bool:
    return overlap(chunk, evidence) >= threshold
