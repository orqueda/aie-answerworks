"""Keyword matching for the lexical ranking: query terms and a plain-Python scorer.

PostgreSQL ranks with its own text search (see `vector_store/pgvector.py`). The scorer here serves
databases without it (the SQLite used by unit tests) and works on already loaded chunk text.
"""

import math
import re
from collections import Counter

_WORD = re.compile(r"\w+", re.UNICODE)

# Words that carry no meaning for matching. PostgreSQL drops its own list through the text search
# configuration, so this only matters for the plain-Python scorer.
STOP_WORDS = frozenset(
    "a an and are as at be by do does for from how i if in is it its of on or that the this to "
    "was what when where which who why will with you your".split()
)


def query_terms(query: str) -> list[str]:
    """Lowercase words of the question without duplicates, in order of appearance."""
    seen: dict[str, None] = {}
    for word in _WORD.findall(query.lower()):
        seen.setdefault(word, None)
    return list(seen)


def keyword_scores(query: str, texts: list[str]) -> list[float]:
    """A BM25-style score of each text for the query terms (0.0 when no term occurs)."""
    terms = [t for t in query_terms(query) if t not in STOP_WORDS] or query_terms(query)
    documents = [Counter(_WORD.findall(text.lower())) for text in texts]
    lengths = [sum(doc.values()) for doc in documents]
    average = (sum(lengths) / len(lengths)) if lengths else 0.0
    k1, b = 1.2, 0.75
    scores = [0.0] * len(texts)
    for term in terms:
        containing = sum(1 for doc in documents if term in doc)
        if not containing:
            continue
        idf = math.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        for i, doc in enumerate(documents):
            frequency = doc.get(term, 0)
            if frequency:
                norm = frequency + k1 * (1 - b + b * lengths[i] / average)
                scores[i] += idf * frequency * (k1 + 1) / norm
    return scores
