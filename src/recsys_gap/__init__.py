"""Measure whether your offline recommender metric predicts online outcomes."""
from .data import Interaction, load_interactions, synthetic_biased_logging, temporal_split
from .drift import js_divergence, mean_shift, psi, psi_verdict
from .evaluate import LoggedAction, evaluate_offline, ips_estimate, simulate_online, snips_estimate
from .gap import Experiment, GapReport, analyze_gap, kendall_tau, pearson, spearman
from .metrics import average_precision, catalog_coverage, gini, ndcg_at_k, recall_at_k
from .models import PopularityRecommender, ShrunkMeanRecommender, UserCFRecommender

__version__ = "0.1.0"
__all__ = [
    "Experiment", "GapReport", "Interaction", "LoggedAction",
    "PopularityRecommender", "ShrunkMeanRecommender", "UserCFRecommender",
    "analyze_gap", "average_precision", "catalog_coverage", "evaluate_offline",
    "gini", "ips_estimate", "js_divergence", "kendall_tau", "load_interactions",
    "mean_shift", "ndcg_at_k", "pearson", "psi", "psi_verdict", "recall_at_k",
    "simulate_online", "snips_estimate", "spearman", "synthetic_biased_logging",
    "temporal_split",
]
