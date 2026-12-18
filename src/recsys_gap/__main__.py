"""CLI: demo | gap experiments.csv | evaluate interactions.csv"""
from __future__ import annotations

import argparse
import csv
import sys

from .data import load_interactions, temporal_split
from .demo import run_demo
from .evaluate import evaluate_offline
from .gap import Experiment, analyze_gap
from .models import default_models


def _cmd_gap(path: str, baseline: str | None) -> int:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    experiments = []
    for row in rows:
        try:
            experiments.append(
                Experiment(row["name"], float(row["offline"]), float(row["online"]))
            )
        except (KeyError, TypeError, ValueError) as exc:
            print(f"bad experiment row {row}: {exc}", file=sys.stderr)
            return 2
    try:
        r = analyze_gap(experiments, baseline=baseline)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"experiments: {r.n}")
    print(f"pearson r:        {r.pearson:.3f}")
    print(f"spearman rho:     {r.spearman:.3f}")
    print(f"kendall tau:      {r.kendall:.3f}")
    print(f"sign agreement:   {r.sign_agreement:.0%} (deltas vs baseline)")
    print(f"online ~ offline: slope {r.slope:.4f}, intercept {r.intercept:.4f}")
    print(f"offline winner:   {r.offline_winner}")
    print(f"online winner:    {r.online_winner} ({'agrees' if r.winner_agrees else 'DISAGREES'})")
    print(f"verdict: {r.verdict}")
    return 0


def _cmd_evaluate(path: str, k: int) -> int:
    interactions = load_interactions(path)
    train, test = temporal_split(interactions)
    catalog = sorted({x.item for x in interactions})
    print(f"{len(interactions)} interactions, {len(catalog)} items, "
          f"temporal split {len(train)} train / {len(test)} test")
    print(f"{'model':<14} {'NDCG':>8} {'Recall':>8} {'MAP':>8} {'coverage':>9} {'gini':>6} {'pop-pct':>8}")
    for model in default_models():
        model.fit(train, catalog)
        r = evaluate_offline(model, test, catalog, k=k)
        print(f"{r.model:<14} {r.ndcg:>8.4f} {r.recall:>8.4f} {r.map_score:>8.4f} "
              f"{r.coverage:>9.3f} {r.exposure_gini:>6.3f} {r.popularity_percentile:>8.3f}")
    print("Offline only: this grades agreement with your logging policy. "
          "Pair it with `gap` on past experiments before shipping on it.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recsys-gap", description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="seeded synthetic offline-vs-online demo (default)")
    gap = sub.add_parser("gap", help="does your offline metric predict online? CSV: name,offline,online")
    gap.add_argument("csv")
    gap.add_argument("--baseline", default=None)
    ev = sub.add_parser("evaluate", help="offline-evaluate baselines on interactions CSV (user,item,rating,timestamp)")
    ev.add_argument("csv")
    ev.add_argument("--k", type=int, default=10)
    args = parser.parse_args(argv)

    if args.command == "gap":
        return _cmd_gap(args.csv, args.baseline)
    if args.command == "evaluate":
        return _cmd_evaluate(args.csv, args.k)
    print(run_demo())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
