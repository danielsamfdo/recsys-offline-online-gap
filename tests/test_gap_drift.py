import unittest

from recsys_gap.drift import bucketize, js_divergence, mean_shift, psi, psi_verdict
from recsys_gap.gap import (
    Experiment,
    analyze_gap,
    kendall_tau,
    linear_regression,
    pearson,
    spearman,
)


class TestCorrelations(unittest.TestCase):
    def test_pearson_perfect(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_spearman_monotonic_nonlinear(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [1, 4, 9, 16]), 1.0)

    def test_spearman_ties(self):
        self.assertAlmostEqual(spearman([1, 1, 2], [1, 1, 2]), 1.0)

    def test_kendall(self):
        self.assertAlmostEqual(kendall_tau([1, 2, 3], [1, 3, 2]), 1 / 3)

    def test_regression(self):
        slope, intercept = linear_regression([0, 1, 2], [1, 3, 5])
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            pearson([1, 2], [1])


class TestGap(unittest.TestCase):
    def test_predictive_metric(self):
        exps = [Experiment(f"m{i}", offline=i / 10, online=i / 100) for i in range(1, 7)]
        r = analyze_gap(exps)
        self.assertAlmostEqual(r.spearman, 1.0)
        self.assertTrue(r.winner_agrees)
        self.assertIn("predictive", r.verdict)
        self.assertNotIn("anti", r.verdict)

    def test_anti_predictive_metric(self):
        exps = [Experiment(f"m{i}", offline=i / 10, online=-i / 100) for i in range(1, 7)]
        r = analyze_gap(exps)
        self.assertAlmostEqual(r.spearman, -1.0)
        self.assertFalse(r.winner_agrees)
        self.assertEqual(r.sign_agreement, 0.0)
        self.assertIn("anti-predictive", r.verdict)

    def test_sign_agreement_vs_named_baseline(self):
        exps = [
            Experiment("base", 0.50, 0.10),
            Experiment("up-up", 0.55, 0.11),
            Experiment("up-down", 0.56, 0.09),
            Experiment("down-down", 0.45, 0.08),
        ]
        r = analyze_gap(exps, baseline="base")
        self.assertAlmostEqual(r.sign_agreement, 2 / 3)

    def test_mixed_verdict_when_signs_agree_but_ranks_invert(self):
        exps = [
            Experiment("base", 0.42, 0.031),
            Experiment("v2", 0.47, 0.034),
            Experiment("v3", 0.51, 0.033),
            Experiment("v4", 0.54, 0.032),
            Experiment("v5", 0.58, 0.030),
        ]
        r = analyze_gap(exps, baseline="base")
        self.assertAlmostEqual(r.spearman, -0.4)
        self.assertIn("mixed", r.verdict)

    def test_too_few_experiments(self):
        with self.assertRaises(ValueError):
            analyze_gap([Experiment("a", 1, 1), Experiment("b", 2, 2)])

    def test_duplicate_names_and_missing_baseline(self):
        exps = [Experiment("a", 1, 1), Experiment("a", 2, 2), Experiment("b", 3, 3)]
        with self.assertRaises(ValueError):
            analyze_gap(exps)
        exps = [Experiment(n, i, i) for i, n in enumerate("abc")]
        with self.assertRaises(ValueError):
            analyze_gap(exps, baseline="nope")


class TestDrift(unittest.TestCase):
    def test_psi_identical_is_zero(self):
        self.assertAlmostEqual(psi({"a": 50, "b": 50}, {"a": 5, "b": 5}), 0.0)

    def test_psi_shifted_is_large(self):
        self.assertGreater(psi({"a": 90, "b": 10}, {"a": 10, "b": 90}), 0.25)

    def test_psi_new_category_registers(self):
        self.assertGreater(psi({"a": 100}, {"a": 50, "b": 50}), 0.25)

    def test_js_bounds(self):
        self.assertAlmostEqual(js_divergence({"a": 1}, {"a": 1}), 0.0)
        self.assertAlmostEqual(js_divergence({"a": 1}, {"b": 1}), 1.0)

    def test_psi_verdict_bands(self):
        self.assertEqual(psi_verdict(0.05), "stable")
        self.assertEqual(psi_verdict(0.2), "moderate shift")
        self.assertEqual(psi_verdict(0.5), "major shift")

    def test_bucketize(self):
        counts = bucketize([1, 2, 3, 10], [2, 5])
        self.assertEqual(counts, {"<=2": 2, "<=5": 1, ">5": 1})
        with self.assertRaises(ValueError):
            bucketize([1], [5, 2])

    def test_mean_shift(self):
        r = mean_shift([1, 2, 3], [2, 3, 4])
        self.assertAlmostEqual(r["difference"], 1.0)
        self.assertGreater(r["cohens_d"], 0)


if __name__ == "__main__":
    unittest.main()
