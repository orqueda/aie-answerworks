"""Merging rankings from different searches into one."""

from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion[K: Hashable](
    rankings: Sequence[Sequence[K]], weights: Sequence[float], k: int
) -> list[tuple[K, float]]:
    """Merge best-first rankings: an item scores the sum over rankings of `weight / (k + rank)`.

    Ranks start at 1. Only positions count, so scores from different searches (a cosine
    similarity and a text rank) need no common scale. Results are best first; ties keep the order
    of the first ranking that listed the item.
    """
    scores: dict[K, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])
