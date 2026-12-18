"""Ranking and catalog metrics. Pure standard library."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def dcg_at_k(ranked: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(
        (2.0 ** relevance.get(item, 0.0) - 1.0) / math.log2(rank + 2)
        for rank, item in enumerate(ranked[:k])
    )


def ndcg_at_k(ranked: Sequence[str], relevance: Mapping[str, float], k: int = 10) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    ideal = sorted(relevance.values(), reverse=True)
    ideal_dcg = sum(
        (2.0 ** rel - 1.0) / math.log2(rank + 2) for rank, rel in enumerate(ideal[:k])
    )
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(ranked, relevance, k) / ideal_dcg


def _relevant(relevance: Mapping[str, float], threshold: float) -> set[str]:
    return {item for item, rel in relevance.items() if rel >= threshold}


def recall_at_k(
    ranked: Sequence[str], relevance: Mapping[str, float], k: int = 10, threshold: float = 1.0
) -> float:
    relevant = _relevant(relevance, threshold)
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(
    ranked: Sequence[str], relevance: Mapping[str, float], k: int = 10, threshold: float = 1.0
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = _relevant(relevance, threshold)
    return len(set(ranked[:k]) & relevant) / k


def average_precision(
    ranked: Sequence[str], relevance: Mapping[str, float], threshold: float = 1.0
) -> float:
    relevant = _relevant(relevance, threshold)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, item in enumerate(ranked, start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def hit_rate_at_k(
    ranked: Sequence[str], relevance: Mapping[str, float], k: int = 10, threshold: float = 1.0
) -> float:
    relevant = _relevant(relevance, threshold)
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def catalog_coverage(recommendations: Iterable[Iterable[str]], catalog_size: int) -> float:
    if catalog_size <= 0:
        raise ValueError("catalog_size must be positive")
    seen: set[str] = set()
    for slate in recommendations:
        seen.update(slate)
    return len(seen) / catalog_size


def gini(values: Sequence[float]) -> float:
    """Gini coefficient in [0, 1]; 0 = perfectly equal exposure."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return 0.0
    if any(v < 0 for v in xs):
        raise ValueError("gini is undefined for negative values")
    total = sum(xs)
    if total == 0:
        return 0.0
    n = len(xs)
    weighted = sum((i + 1) * v for i, v in enumerate(xs))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def mean_popularity_percentile(
    recommendations: Iterable[Iterable[str]], popularity: Mapping[str, float]
) -> float:
    """Mean popularity percentile (0-1) of recommended items.

    0.9 means the average recommendation sits at the 90th popularity
    percentile — a quick read on how hard a model leans on head items.
    """
    if not popularity:
        return 0.0
    ordered = sorted(popularity.values())
    n = len(ordered)

    def percentile(value: float) -> float:
        # Fraction of catalog at or below this popularity.
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if ordered[mid] <= value:
                lo = mid + 1
            else:
                hi = mid
        return lo / n

    vals = [percentile(popularity[item]) for slate in recommendations for item in slate if item in popularity]
    return sum(vals) / len(vals) if vals else 0.0
