"""Deterministic demo: biased logging makes the offline winner the
wrong ship decision. No API key, no download, seeded throughout."""
from __future__ import annotations

from .data import synthetic_biased_logging
from .drift import bucketize, js_divergence, psi, psi_verdict
from .evaluate import evaluate_offline, simulate_online
from .gap import Experiment, analyze_gap
from .models import default_models


def run_demo() -> str:
    # Stress scenario: exposure proportional to popularity**3. Strong,
    # but it is the direction every production logging policy leans.
    data = synthetic_biased_logging(popularity_bias=3.0, interactions_per_user=15)
    lines: list[str] = []
    lines.append("RecSys offline-online gap — synthetic demo (seeded, no API key)")
    lines.append(
        f"Logging policy exposes items ~ popularity^3; {len(data.users)} users, "
        f"{len(data.items)} items, {len(data.train)} train / {len(data.test)} test "
        "interactions (temporal split)."
    )
    lines.append("")
    lines.append(
        f"{'model':<14} {'NDCG@10':>8} {'Recall@10':>10} {'coverage':>9} "
        f"{'pop-pct':>8} {'online clicks/slate':>20} {'online utility':>15}"
    )
    experiments: list[Experiment] = []
    for model in default_models():
        model.fit(data.train, data.items)
        off = evaluate_offline(model, data.test, data.items, popularity=data.popularity)
        on = simulate_online(model, data.users, data.true_utility)
        experiments.append(Experiment(model.name, off.ndcg, on.expected_clicks_per_slate))
        lines.append(
            f"{model.name:<14} {off.ndcg:>8.4f} {off.recall:>10.4f} "
            f"{off.coverage:>9.3f} {off.popularity_percentile:>8.3f} "
            f"{on.expected_clicks_per_slate:>20.4f} {on.expected_utility_per_slate:>15.3f}"
        )

    report = analyze_gap(experiments, baseline="popularity")
    lines.append("")
    lines.append(f"Offline winner: {report.offline_winner}   Online winner: {report.online_winner}")
    lines.append(
        f"Across {report.n} models: Spearman rho = {report.spearman:.3f}, "
        f"Pearson r = {report.pearson:.3f}, sign agreement vs popularity = "
        f"{report.sign_agreement:.0%}"
    )
    lines.append(f"Verdict: {report.verdict}")

    # Drift between train-window and test-window exposure, bucketed by
    # item-popularity quartile (per-item PSI is meaningless when most
    # items have zero count in a window).
    pops = sorted(data.popularity.values())
    edges = [pops[len(pops) // 4], pops[len(pops) // 2], pops[3 * len(pops) // 4]]
    train_exp = bucketize([data.popularity[x.item] for x in data.train], edges)
    test_exp = bucketize([data.popularity[x.item] for x in data.test], edges)
    p = psi(train_exp, test_exp)
    lines.append("")
    lines.append(
        f"Train->test popularity-quartile exposure drift: PSI = {p:.4f} "
        f"({psi_verdict(p)}), JS divergence = {js_divergence(train_exp, test_exp):.4f} bits"
    )
    lines.append(
        "Read: offline NDCG grades agreement with a popularity-biased log. "
        "Check the gap on your own past experiments before trusting it to ship."
    )
    return "\n".join(lines)
