import csv
import tempfile
import unittest
from pathlib import Path

from recsys_gap.data import (
    Interaction,
    load_interactions,
    random_split,
    synthetic_biased_logging,
    temporal_split,
)
from recsys_gap.evaluate import LoggedAction, evaluate_offline, ips_estimate, simulate_online, snips_estimate
from recsys_gap.models import PopularityRecommender, ShrunkMeanRecommender, UserCFRecommender


class TestData(unittest.TestCase):
    def test_load_csv_with_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ratings.csv"
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["userId", "movieId", "rating", "timestamp"])
                w.writerow([1, 10, 4.5, 100])
                w.writerow([1, 11, 3.0, 200])
            rows = load_interactions(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].item, "10")
        self.assertEqual(rows[0].timestamp, 100.0)

    def test_load_csv_missing_column_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.csv"
            path.write_text("user,rating\nu1,5\n")
            with self.assertRaises(ValueError):
                load_interactions(path)

    def test_temporal_split_puts_latest_in_test(self):
        rows = [Interaction("u", f"i{t}", 5.0, float(t)) for t in range(10)]
        train, test = temporal_split(rows, 0.3)
        self.assertTrue(all(x.timestamp < 7 for x in train))
        self.assertTrue(all(x.timestamp >= 7 for x in test))

    def test_random_split_is_seeded_and_complete(self):
        rows = [Interaction("u", f"i{t}", 5.0, float(t)) for t in range(20)]
        a_train, a_test = random_split(rows, 0.25, seed=3)
        b_train, b_test = random_split(rows, 0.25, seed=3)
        self.assertEqual(a_test, b_test)
        self.assertEqual(len(a_train) + len(a_test), 20)

    def test_synthetic_is_deterministic_and_biased(self):
        a = synthetic_biased_logging(popularity_bias=3.0, interactions_per_user=15)
        b = synthetic_biased_logging(popularity_bias=3.0, interactions_per_user=15)
        self.assertEqual(a.train, b.train)
        # Logged items skew popular vs the catalog average.
        catalog_mean = sum(a.popularity.values()) / len(a.popularity)
        logged_mean = sum(a.popularity[x.item] for x in a.train) / len(a.train)
        self.assertGreater(logged_mean, catalog_mean)


class TestModelsAndEvaluation(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_biased_logging(popularity_bias=3.0, interactions_per_user=15)

    def test_popularity_recommends_most_logged_first(self):
        rows = [
            Interaction("u1", "hot", 5, 1), Interaction("u2", "hot", 5, 2),
            Interaction("u3", "hot", 4, 3), Interaction("u1", "cold", 5, 4),
        ]
        model = PopularityRecommender().fit(rows, ["hot", "cold", "new"])
        self.assertEqual(model.recommend("u9", k=1), ["hot"])

    def test_recommend_excludes_seen(self):
        model = PopularityRecommender().fit(self.data.train, self.data.items)
        user = self.data.users[0]
        seen = {x.item for x in self.data.train if x.user == user}
        self.assertTrue(seen.isdisjoint(model.recommend(user, k=10)))

    def test_shrunk_mean_prefers_many_good_ratings(self):
        rows = [Interaction(f"u{i}", "proven", 4.8, i) for i in range(50)]
        rows += [Interaction("u0", "one-hit", 5.0, 99)]
        rows += [Interaction(f"v{i}", "bad", 1.0, i) for i in range(50)]
        model = ShrunkMeanRecommender().fit(rows, ["proven", "one-hit", "bad"])
        self.assertGreater(model.score("u0", "proven"), model.score("u0", "one-hit"))

    def test_offline_winner_differs_from_online_winner_in_demo_scenario(self):
        # The headline phenomenon, pinned as a regression test.
        results = {}
        for model in (PopularityRecommender(), UserCFRecommender()):
            model.fit(self.data.train, self.data.items)
            off = evaluate_offline(model, self.data.test, self.data.items,
                                   popularity=self.data.popularity)
            on = simulate_online(model, self.data.users, self.data.true_utility)
            results[model.name] = (off.ndcg, on.expected_clicks_per_slate)
        self.assertGreater(results["popularity"][0], results["user-cf"][0])  # offline
        self.assertLess(results["popularity"][1], results["user-cf"][1])     # online

    def test_simulate_online_is_deterministic(self):
        model = UserCFRecommender().fit(self.data.train, self.data.items)
        a = simulate_online(model, self.data.users, self.data.true_utility)
        b = simulate_online(model, self.data.users, self.data.true_utility)
        self.assertEqual(a, b)


class TestOPE(unittest.TestCase):
    def setUp(self):
        # Logging policy took the target action half the time (p=0.5),
        # earning reward 1 whenever it did.
        self.logged = [
            LoggedAction("target", 0.5, 1.0),
            LoggedAction("other", 0.5, 0.0),
            LoggedAction("target", 0.5, 1.0),
            LoggedAction("other", 0.5, 0.0),
        ]
        self.target = ["target"] * 4

    def test_ips_recovers_true_value(self):
        self.assertAlmostEqual(ips_estimate(self.logged, self.target), 1.0)

    def test_snips_recovers_true_value(self):
        self.assertAlmostEqual(snips_estimate(self.logged, self.target), 1.0)

    def test_ips_clipping_caps_weight(self):
        logged = [LoggedAction("target", 0.01, 1.0)]
        self.assertAlmostEqual(ips_estimate(logged, ["target"]), 100.0)
        self.assertAlmostEqual(ips_estimate(logged, ["target"], clip=10), 10.0)

    def test_no_overlap_is_zero_not_crash(self):
        logged = [LoggedAction("other", 0.5, 1.0)]
        self.assertEqual(ips_estimate(logged, ["target"]), 0.0)
        self.assertEqual(snips_estimate(logged, ["target"]), 0.0)

    def test_bad_propensity_raises(self):
        with self.assertRaises(ValueError):
            ips_estimate([LoggedAction("a", 0.0, 1.0)], ["a"])


if __name__ == "__main__":
    unittest.main()
