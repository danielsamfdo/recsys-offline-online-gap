"""Small deterministic recommenders — baselines, not contenders.

The point is comparing what offline evaluation says about them with
what an online slate would actually earn.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

from .data import Interaction


class Recommender:
    name = "base"

    def fit(self, interactions: list[Interaction], catalog: list[str]) -> "Recommender":
        self.catalog = list(catalog)
        self.seen: dict[str, set[str]] = defaultdict(set)
        for x in interactions:
            self.seen[x.user].add(x.item)
        return self

    def score(self, user: str, item: str) -> float:  # pragma: no cover - overridden
        raise NotImplementedError

    def recommend(self, user: str, k: int = 10, exclude_seen: bool = True) -> list[str]:
        seen = self.seen.get(user, set()) if exclude_seen else set()
        ranked = sorted(
            (i for i in self.catalog if i not in seen),
            key=lambda i: (-self.score(user, i), i),
        )
        return ranked[:k]


class PopularityRecommender(Recommender):
    """Rank by logged interaction count. The offline-metric darling."""

    name = "popularity"

    def fit(self, interactions, catalog):
        super().fit(interactions, catalog)
        self.counts: dict[str, int] = defaultdict(int)
        for x in interactions:
            self.counts[x.item] += 1
        return self

    def score(self, user, item):
        return float(self.counts.get(item, 0))


class ShrunkMeanRecommender(Recommender):
    """Rank by mean rating shrunk toward the global mean (Bayesian average)."""

    name = "shrunk-mean"

    def __init__(self, prior_weight: float = 10.0):
        self.prior_weight = prior_weight

    def fit(self, interactions, catalog):
        super().fit(interactions, catalog)
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for x in interactions:
            sums[x.item] += x.rating
            counts[x.item] += 1
        self.global_mean = sum(sums.values()) / max(1, sum(counts.values()))
        self.scores = {
            item: (sums.get(item, 0.0) + self.prior_weight * self.global_mean)
            / (counts.get(item, 0) + self.prior_weight)
            for item in self.catalog
        }
        return self

    def score(self, user, item):
        return self.scores.get(item, self.global_mean)


class UserCFRecommender(Recommender):
    """User-based collaborative filtering with cosine similarity.

    Personalized, so it can surface a niche item this user will love
    that the logged test set barely contains.
    """

    name = "user-cf"

    def __init__(self, neighbors: int = 20):
        self.neighbors = neighbors

    def fit(self, interactions, catalog):
        super().fit(interactions, catalog)
        self.ratings: dict[str, dict[str, float]] = defaultdict(dict)
        for x in interactions:
            self.ratings[x.user][x.item] = x.rating
        self.user_mean = {
            u: sum(r.values()) / len(r) for u, r in self.ratings.items() if r
        }
        self._sim_cache: dict[str, list[tuple[str, float]]] = {}
        # Inverted index: item -> users who rated it (keeps fit/score fast).
        self.item_users: dict[str, list[str]] = defaultdict(list)
        for u, r in self.ratings.items():
            for item in r:
                self.item_users[item].append(u)
        return self

    def _similarity(self, a: str, b: str) -> float:
        ra, rb = self.ratings.get(a, {}), self.ratings.get(b, {})
        common = set(ra) & set(rb)
        if len(common) < 2:
            return 0.0
        ma, mb = self.user_mean[a], self.user_mean[b]
        num = sum((ra[i] - ma) * (rb[i] - mb) for i in common)
        den = math.sqrt(
            sum((ra[i] - ma) ** 2 for i in common)
            * sum((rb[i] - mb) ** 2 for i in common)
        )
        return num / den if den else 0.0

    def _neighbors_of(self, user: str) -> list[tuple[str, float]]:
        if user not in self._sim_cache:
            candidates: set[str] = set()
            for item in self.ratings.get(user, {}):
                candidates.update(self.item_users.get(item, []))
            candidates.discard(user)
            sims = [(other, self._similarity(user, other)) for other in candidates]
            sims = [(o, s) for o, s in sims if s > 0]
            sims.sort(key=lambda t: -t[1])
            self._sim_cache[user] = sims[: self.neighbors]
        return self._sim_cache[user]

    def score(self, user, item):
        base = self.user_mean.get(user, 3.0)
        num = den = 0.0
        for other, sim in self._neighbors_of(user):
            rating = self.ratings.get(other, {}).get(item)
            if rating is not None:
                num += sim * (rating - self.user_mean[other])
                den += abs(sim)
        return base + num / den if den else base


class RandomRecommender(Recommender):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, interactions, catalog):
        super().fit(interactions, catalog)
        rng = random.Random(self.seed)
        self.scores = {item: rng.random() for item in self.catalog}
        return self

    def score(self, user, item):
        return self.scores.get(item, 0.0)


def default_models() -> list[Recommender]:
    return [
        PopularityRecommender(),
        ShrunkMeanRecommender(),
        UserCFRecommender(),
        RandomRecommender(),
    ]
