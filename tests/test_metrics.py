import unittest

from recsys_gap.metrics import (
    average_precision,
    catalog_coverage,
    gini,
    hit_rate_at_k,
    mean_popularity_percentile,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.rel = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}

    def test_perfect_ndcg_is_one(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c", "d"], self.rel, 4), 1.0)

    def test_reversed_ndcg_below_perfect(self):
        self.assertLess(ndcg_at_k(["d", "c", "b", "a"], self.rel, 4), 0.6)

    def test_ndcg_no_relevant_is_zero(self):
        self.assertEqual(ndcg_at_k(["x"], {"x": 0.0}, 1), 0.0)

    def test_ndcg_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], self.rel, 0)

    def test_recall_and_precision(self):
        # threshold 2 -> relevant = {a, b}
        self.assertAlmostEqual(recall_at_k(["a", "x"], self.rel, 2, threshold=2), 0.5)
        self.assertAlmostEqual(precision_at_k(["a", "x"], self.rel, 2, threshold=2), 0.5)

    def test_average_precision(self):
        # relevant {a,b}; hits at ranks 1 and 3 -> (1/1 + 2/3) / 2
        self.assertAlmostEqual(
            average_precision(["a", "x", "b"], self.rel, threshold=2), (1 + 2 / 3) / 2
        )

    def test_hit_rate(self):
        self.assertEqual(hit_rate_at_k(["x", "a"], self.rel, 2, threshold=2), 1.0)
        self.assertEqual(hit_rate_at_k(["x", "y"], self.rel, 2, threshold=2), 0.0)

    def test_coverage(self):
        self.assertAlmostEqual(catalog_coverage([["a", "b"], ["b", "c"]], 6), 0.5)
        with self.assertRaises(ValueError):
            catalog_coverage([["a"]], 0)

    def test_gini_equal_is_zero(self):
        self.assertAlmostEqual(gini([5, 5, 5, 5]), 0.0)

    def test_gini_concentrated_is_high(self):
        self.assertGreater(gini([0, 0, 0, 100]), 0.7)

    def test_gini_rejects_negative(self):
        with self.assertRaises(ValueError):
            gini([1, -1])

    def test_popularity_percentile_head_vs_tail(self):
        pop = {f"i{i}": float(i) for i in range(100)}
        self.assertGreater(mean_popularity_percentile([["i99"]], pop), 0.99)
        self.assertLess(mean_popularity_percentile([["i0"]], pop), 0.02)


if __name__ == "__main__":
    unittest.main()
