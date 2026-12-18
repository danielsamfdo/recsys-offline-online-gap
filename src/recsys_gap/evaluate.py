"""Offline evaluation, expected-online simulation, and off-policy
estimation (IPS / SNIPS) for logged bandit feedback."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .data import Interaction
from .metrics import (
    average_precision,
    catalog_coverage,
    gini,
    mean_popularity_percentile,
    ndcg_at_k,
    recall_at_k,
)
from .models import Recommender


@dataclass
class OfflineResult:
    model: str
    ndcg: float
    recall: float
    map_score: float
    coverage: float
    exposure_gini: float
    popularity_percentile: float
    users_evaluated: int


def evaluate_offline(
    model: Recommender,
    test: list[Interaction],
    catalog: list[str],
    k: int = 10,
    relevance_threshold: float = 4.0,
    popularity: dict[str, float] | None = None,
) -> OfflineResult:
    """Rank metrics against held-out logged interactions.

    Remember what this measures: agreement with the logging policy's
    exposure, filtered by who bothered to rate. It is not user value.
    """
    relevance: dict[str, dict[str, float]] = defaultdict(dict)
    for x in test:
        # Graded relevance: only above-threshold ratings count, scaled 0-1+.
        relevance[x.user][x.item] = max(0.0, x.rating - relevance_threshold + 1.0)
    if popularity is None:
        popularity = defaultdict(float)
        for x in test:
            popularity[x.item] += 1.0

    ndcgs, recalls, aps, slates = [], [], [], []
    exposure: dict[str, int] = defaultdict(int)
    for user, rel in relevance.items():
        if not any(v > 0 for v in rel.values()):
            continue
        slate = model.recommend(user, k=k)
        slates.append(slate)
        for item in slate:
            exposure[item] += 1
        ndcgs.append(ndcg_at_k(slate, rel, k))
        recalls.append(recall_at_k(slate, rel, k, threshold=1.0))
        aps.append(average_precision(slate, rel, threshold=1.0))
    n = len(ndcgs)
    if n == 0:
        raise ValueError("no test users with a relevant item")
    return OfflineResult(
        model=model.name,
        ndcg=sum(ndcgs) / n,
        recall=sum(recalls) / n,
        map_score=sum(aps) / n,
        coverage=catalog_coverage(slates, len(catalog)),
        exposure_gini=gini([exposure.get(i, 0) for i in catalog]),
        popularity_percentile=mean_popularity_percentile(slates, popularity),
        users_evaluated=n,
    )


@dataclass
class OnlineResult:
    model: str
    expected_clicks_per_slate: float
    expected_utility_per_slate: float
    coverage: float


def simulate_online(
    model: Recommender,
    users: list[str],
    true_utility: dict[str, dict[str, float]],
    k: int = 10,
    position_decay: float = 0.85,
    click_threshold: float = 3.2,
    click_scale: float = 1.2,
) -> OnlineResult:
    """Expected online outcome of each model's slate.

    Click probability is a logistic in true utility, discounted by
    position (examination bias). Expectations, not sampled clicks, so
    the comparison is deterministic and reproducible.
    """
    if not users:
        raise ValueError("no users")
    total_clicks = total_utility = 0.0
    slates = []
    for user in users:
        slate = model.recommend(user, k=k)
        slates.append(slate)
        for rank, item in enumerate(slate):
            utility = true_utility[user][item]
            p_click = 1.0 / (1.0 + math.exp(-click_scale * (utility - click_threshold)))
            total_clicks += p_click * (position_decay**rank)
            total_utility += utility * (position_decay**rank)
    catalog_size = len(next(iter(true_utility.values()))) if true_utility else 0
    return OnlineResult(
        model=model.name,
        expected_clicks_per_slate=total_clicks / len(users),
        expected_utility_per_slate=total_utility / len(users),
        coverage=catalog_coverage(slates, catalog_size) if catalog_size else 0.0,
    )


@dataclass(frozen=True)
class LoggedAction:
    action: str
    propensity: float  # probability the logging policy took this action
    reward: float


def ips_estimate(
    logged: list[LoggedAction],
    target_actions: list[str],
    clip: float | None = None,
) -> float:
    """Inverse propensity scoring for a deterministic target policy.

    Only logged rows where the logging policy happened to take the
    target action contribute, reweighted by 1/propensity. Unbiased
    when propensities are true and support holds; high-variance when
    propensities are tiny — clip to trade a little bias for variance.
    """
    if len(logged) != len(target_actions) or not logged:
        raise ValueError("logged and target_actions must be equal and non-empty")
    total = 0.0
    for row, target in zip(logged, target_actions):
        if not 0 < row.propensity <= 1:
            raise ValueError("propensities must be in (0, 1]")
        if row.action == target:
            weight = 1.0 / row.propensity
            if clip is not None:
                weight = min(weight, clip)
            total += weight * row.reward
    return total / len(logged)


def snips_estimate(
    logged: list[LoggedAction],
    target_actions: list[str],
    clip: float | None = None,
) -> float:
    """Self-normalized IPS: divide by the sum of weights, not by n.

    Usually far lower variance than IPS at a small bias cost.
    """
    if len(logged) != len(target_actions) or not logged:
        raise ValueError("logged and target_actions must be equal and non-empty")
    num = den = 0.0
    for row, target in zip(logged, target_actions):
        if not 0 < row.propensity <= 1:
            raise ValueError("propensities must be in (0, 1]")
        if row.action == target:
            weight = 1.0 / row.propensity
            if clip is not None:
                weight = min(weight, clip)
            num += weight * row.reward
            den += weight
    return num / den if den else 0.0
