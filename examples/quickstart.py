"""Quickstart: grade your own past experiments, then run the demo.

    PYTHONPATH=src python examples/quickstart.py
"""
from recsys_gap import Experiment, analyze_gap
from recsys_gap.demo import run_demo

# Replace with your real experiment history: one row per variant you
# actually shipped or A/B tested, offline metric vs online metric.
history = [
    Experiment("popularity-baseline", offline=0.42, online=0.031),
    Experiment("matrix-factorization", offline=0.47, online=0.034),
    Experiment("two-tower-v1", offline=0.51, online=0.033),
    Experiment("two-tower-v2", offline=0.54, online=0.032),
    Experiment("reranker-v1", offline=0.58, online=0.030),
]

report = analyze_gap(history, baseline="popularity-baseline")
print(f"Spearman rho:   {report.spearman:.3f}")
print(f"Sign agreement: {report.sign_agreement:.0%}")
print(f"Offline winner: {report.offline_winner}")
print(f"Online winner:  {report.online_winner}")
print(f"Verdict: {report.verdict}")
print()
print(run_demo())
