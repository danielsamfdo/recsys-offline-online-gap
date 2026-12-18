"""Distribution drift between a reference window and a current window."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

_EPS = 1e-9


def _normalize(counts: Mapping[str, float]) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("counts must sum to a positive value")
    return {k: v / total for k, v in counts.items()}


def psi(expected: Mapping[str, float], actual: Mapping[str, float]) -> float:
    """Population Stability Index over categorical buckets.

    Rules of thumb: < 0.1 no meaningful shift, 0.1-0.25 moderate,
    > 0.25 major shift. Buckets missing on one side are floored at
    a small epsilon so a brand-new category registers as drift
    instead of crashing or vanishing.
    """
    e = _normalize(expected)
    a = _normalize(actual)
    total = 0.0
    for key in set(e) | set(a):
        ev = max(e.get(key, 0.0), _EPS)
        av = max(a.get(key, 0.0), _EPS)
        total += (av - ev) * math.log(av / ev)
    return total


def js_divergence(p_counts: Mapping[str, float], q_counts: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence in bits, in [0, 1]. Symmetric, bounded."""
    p = _normalize(p_counts)
    q = _normalize(q_counts)
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}

    def kl(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        return sum(
            a.get(k, 0.0) * math.log2(a[k] / b[k]) for k in keys if a.get(k, 0.0) > 0
        )

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def psi_verdict(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "moderate shift"
    return "major shift"


def bucketize(values: Sequence[float], edges: Sequence[float]) -> dict[str, int]:
    """Bucket numeric values by sorted edges, e.g. rating or popularity."""
    if list(edges) != sorted(edges):
        raise ValueError("edges must be sorted")
    counts: dict[str, int] = {}
    for v in values:
        label = f">{edges[-1]}" if edges and v > edges[-1] else None
        if label is None:
            for edge in edges:
                if v <= edge:
                    label = f"<={edge}"
                    break
        counts[label or "all"] = counts.get(label or "all", 0) + 1
    return counts


def mean_shift(reference: Sequence[float], current: Sequence[float]) -> dict[str, float]:
    """Mean change in raw and pooled-standard-deviation units (Cohen's d)."""
    if len(reference) < 2 or len(current) < 2:
        raise ValueError("need at least 2 values per window")

    def mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    def var(xs: Sequence[float]) -> float:
        m = mean(xs)
        return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

    pooled = math.sqrt(
        ((len(reference) - 1) * var(reference) + (len(current) - 1) * var(current))
        / (len(reference) + len(current) - 2)
    )
    diff = mean(current) - mean(reference)
    return {
        "reference_mean": mean(reference),
        "current_mean": mean(current),
        "difference": diff,
        "cohens_d": diff / pooled if pooled else 0.0,
    }
