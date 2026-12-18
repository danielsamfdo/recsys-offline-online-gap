"""Interaction data: CSV loading (MovieLens-shaped), splits, and a
seeded synthetic generator whose logging policy is popularity-biased —
the standard way offline metrics learn to love head items."""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Interaction:
    user: str
    item: str
    rating: float
    timestamp: float = 0.0


_ALIASES = {
    "user": ("user", "user_id", "userid", "userId"),
    "item": ("item", "item_id", "itemid", "itemId", "movie_id", "movieId"),
    "rating": ("rating", "score", "label", "reward"),
    "timestamp": ("timestamp", "time", "ts"),
}


def load_interactions(path: str | Path) -> list[Interaction]:
    """Load a CSV with user/item/rating[/timestamp] columns (aliases ok)."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")
        cols: dict[str, str] = {}
        for field, aliases in _ALIASES.items():
            for alias in aliases:
                if alias in reader.fieldnames:
                    cols[field] = alias
                    break
        missing = {"user", "item", "rating"} - set(cols)
        if missing:
            raise ValueError(f"CSV missing columns for: {sorted(missing)}")
        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                rows.append(
                    Interaction(
                        user=str(row[cols["user"]]),
                        item=str(row[cols["item"]]),
                        rating=float(row[cols["rating"]]),
                        timestamp=float(row[cols["timestamp"]]) if "timestamp" in cols and row[cols["timestamp"]] else 0.0,
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"bad row at line {line}: {row}") from exc
    if not rows:
        raise ValueError("CSV contains no interactions")
    return rows


def temporal_split(
    interactions: list[Interaction], test_fraction: float = 0.2
) -> tuple[list[Interaction], list[Interaction]]:
    """Split by time: the latest interactions are the test set.

    A random split leaks the future into training and flatters every
    model; a temporal split is the cheapest honesty upgrade available.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    ordered = sorted(interactions, key=lambda x: x.timestamp)
    cut = int(len(ordered) * (1 - test_fraction))
    if cut == 0 or cut == len(ordered):
        raise ValueError("not enough interactions to split")
    return ordered[:cut], ordered[cut:]


def random_split(
    interactions: list[Interaction], test_fraction: float = 0.2, seed: int = 0
) -> tuple[list[Interaction], list[Interaction]]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    shuffled = list(interactions)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_fraction))
    return shuffled[:cut], shuffled[cut:]


def _log_uniform(rng: random.Random) -> float:
    return math.log(max(rng.random(), 1e-12))


@dataclass
class SyntheticData:
    train: list[Interaction]
    test: list[Interaction]
    users: list[str]
    items: list[str]
    true_utility: dict[str, dict[str, float]]  # user -> item -> utility in [0, 5]
    popularity: dict[str, float]  # item -> logging exposure weight


def synthetic_biased_logging(
    n_users: int = 120,
    n_items: int = 100,
    n_topics: int = 5,
    interactions_per_user: int = 40,
    popularity_bias: float = 2.0,
    seed: int = 7,
) -> SyntheticData:
    """Generate interactions logged under a popularity-biased policy.

    Each user loves one topic; each item has a topic and a quality.
    True utility rewards topic match + quality. But the logging policy
    exposes items with probability proportional to popularity**bias,
    and popularity is only weakly related to quality — so the logged
    data (train AND test) over-represents popular items regardless of
    whether this user would love them. That is the offline-online gap
    in miniature: a popularity model looks great on logged test data
    and mediocre when real users see the slate.
    """
    rng = random.Random(seed)
    users = [f"u{i}" for i in range(n_users)]
    items = [f"i{i}" for i in range(n_items)]
    user_topic = {u: rng.randrange(n_topics) for u in users}
    item_topic = {i: rng.randrange(n_topics) for i in items}
    quality = {i: rng.betavariate(2.0, 2.0) for i in items}  # in (0, 1)
    popularity = {i: rng.lognormvariate(0.0, 1.0) for i in items}
    weights = [popularity[i] ** popularity_bias for i in items]

    true_utility: dict[str, dict[str, float]] = {}
    for u in users:
        true_utility[u] = {}
        for i in items:
            match = 1.0 if item_topic[i] == user_topic[u] else 0.0
            true_utility[u][i] = 5.0 * (0.65 * match + 0.35 * quality[i])

    interactions: list[Interaction] = []
    for u in users:
        # Weighted sampling without replacement (exponential race):
        # key ~ Exp(1)/weight, smallest keys are the exposed items.
        keyed = sorted(
            zip(items, weights), key=lambda iw: -_log_uniform(rng) / iw[1]
        )
        for item, _w in keyed[:interactions_per_user]:
            rating = true_utility[u][item] + rng.gauss(0, 0.6)
            rating = min(5.0, max(1.0, rating))
            # Timestamps independent of item popularity, so a temporal
            # split does not manufacture drift that was never there.
            ts = rng.randrange(1_000_000)
            interactions.append(Interaction(u, item, round(rating, 3), float(ts)))
    train, test = temporal_split(interactions, test_fraction=0.25)
    return SyntheticData(train, test, users, items, true_utility, popularity)
