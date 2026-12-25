"""Bootstrap intervals and paired differences. Seeded, so a report is reproducible."""

import random
from collections.abc import Sequence
from statistics import mean

RESAMPLES = 1000
SEED = 20261224


def bootstrap_ci(
    values: Sequence[float], level: float = 0.95, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean with a percentile interval; (nan-free) zeros for an empty sample."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(RESAMPLES))
    low = means[int((1 - level) / 2 * RESAMPLES)]
    high = means[min(RESAMPLES - 1, int((1 + level) / 2 * RESAMPLES))]
    return mean(values), low, high


def paired_difference(
    base: Sequence[float], other: Sequence[float], seed: int = SEED
) -> tuple[float, float, float]:
    """Mean of (other - base) over the same questions, with its interval."""
    if len(base) != len(other):
        raise ValueError("paired samples must have the same length")
    return bootstrap_ci([b - a for a, b in zip(base, other, strict=True)], seed=seed)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]
