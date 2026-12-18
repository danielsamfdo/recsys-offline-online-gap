"""Does your offline metric predict online outcomes at all?

Feed it past experiments (one row per model variant: offline metric,
online metric) and it reports correlation, sign agreement on deltas
vs a baseline, and a plain-language verdict. A metric that cannot
rank your past experiments cannot rank your next one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Sequence


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need equal-length series of at least 2 points")
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # average rank for ties, 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need equal-length series of at least 2 points")
    return pearson(_ranks(xs), _ranks(ys))


def kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need equal-length series of at least 2 points")
    concordant = discordant = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 0.0


def linear_regression(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Return (slope, intercept) of the least-squares fit y ~ x."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need equal-length series of at least 2 points")
    mx, my = _mean(xs), _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return slope, my - slope * mx


@dataclass(frozen=True)
class Experiment:
    name: str
    offline: float
    online: float


@dataclass(frozen=True)
class GapReport:
    n: int
    pearson: float
    spearman: float
    kendall: float
    sign_agreement: float  # fraction of non-baseline variants whose delta sign matches
    slope: float
    intercept: float
    offline_winner: str
    online_winner: str
    winner_agrees: bool
    verdict: str


def analyze_gap(experiments: Sequence[Experiment], baseline: str | None = None) -> GapReport:
    if len(experiments) < 3:
        raise ValueError("need at least 3 experiments to judge a metric")
    names = [e.name for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError("experiment names must be unique")
    base = next((e for e in experiments if e.name == baseline), experiments[0])
    if baseline is not None and base.name != baseline:
        raise ValueError(f"baseline {baseline!r} not in experiments")

    xs = [e.offline for e in experiments]
    ys = [e.online for e in experiments]
    rho = spearman(xs, ys)
    slope, intercept = linear_regression(xs, ys)

    agree = counted = 0
    for e in experiments:
        if e.name == base.name:
            continue
        d_off, d_on = e.offline - base.offline, e.online - base.online
        if d_off == 0 or d_on == 0:
            continue
        counted += 1
        agree += 1 if (d_off > 0) == (d_on > 0) else 0
    sign_agreement = agree / counted if counted else 0.0

    offline_winner = max(experiments, key=lambda e: e.offline).name
    online_winner = max(experiments, key=lambda e: e.online).name

    if rho >= 0.7 and sign_agreement >= 0.75:
        verdict = "offline metric is predictive — trust it for ranking, verify winners online"
    elif rho >= 0.4:
        verdict = "offline metric is weakly predictive — use it to screen, not to ship"
    elif rho > -0.4:
        verdict = "offline metric is uninformative — it does not rank online outcomes"
    elif sign_agreement >= 0.5:
        verdict = (
            "mixed — offline gains usually beat the baseline online, but ranking "
            "among variants anti-correlates; do not use it to pick the winner"
        )
    else:
        verdict = "offline metric is anti-predictive — optimizing it likely hurts online"

    return GapReport(
        n=len(experiments),
        pearson=pearson(xs, ys),
        spearman=rho,
        kendall=kendall_tau(xs, ys),
        sign_agreement=sign_agreement,
        slope=slope,
        intercept=intercept,
        offline_winner=offline_winner,
        online_winner=online_winner,
        winner_agrees=offline_winner == online_winner,
        verdict=verdict,
    )
