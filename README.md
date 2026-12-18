# RecSys Offline–Online Gap Toolkit

Your offline NDCG went up. Your A/B test went down. This toolkit measures
whether your offline metric predicts online outcomes at all — before you
ship on it again.

No API key, no download, no dependencies. Python ≥ 3.10, standard library
only.

## Demo

```bash
pip install -e .
python -m recsys_gap            # seeded synthetic demo
# or without installing:
PYTHONPATH=src python3 -m recsys_gap
```

The demo logs interactions under a popularity-biased policy (exposure ∝
popularity³ — the direction every production logging policy leans), trains
four baselines, and grades them twice: offline NDCG@10 against the held-out
log, and expected online clicks when real users (with known true utility)
see the slate.

```
model           NDCG@10  Recall@10  coverage  pop-pct  online clicks/slate  online utility
popularity       0.5533     0.4183     0.230    0.889               0.9231           7.247
shrunk-mean      0.0370     0.0654     0.150    0.629               1.0366           8.426
user-cf          0.2984     0.3856     0.580    0.678               2.4801          14.896
random           0.0730     0.0980     0.130    0.380               1.0323           7.924

Offline winner: popularity   Online winner: user-cf
Across 4 models: Spearman rho = -0.400, Pearson r = 0.092, sign agreement vs popularity = 0%
Verdict: offline metric is anti-predictive — optimizing it likely hurts online
```

The popularity model "wins" offline by a wide margin and is *last* online —
worse than random. That is not a bug in the demo; it is what offline
evaluation on biased logs does. The held-out test set was exposed by the
same popularity-biased policy, so agreeing with it is mostly agreeing with
the logging policy.

## Grade your own metric

The most useful command takes your experiment history — one row per variant
you actually A/B tested, offline metric vs online metric:

```bash
python -m recsys_gap gap examples/experiments.csv --baseline popularity-baseline
```

```
experiments: 5
pearson r:        -0.332
spearman rho:     -0.400
kendall tau:      -0.400
sign agreement:   75% (deltas vs baseline)
offline winner:   reranker-v1
online winner:    matrix-factorization (DISAGREES)
verdict: mixed — offline gains usually beat the baseline online, but ranking
among variants anti-correlates; do not use it to pick the winner
```

Spearman/Kendall (rank correlation) are the headline numbers: shipping
decisions are ranking decisions, so the metric has to rank variants, not
just move in the same direction on average. Sign agreement answers the
cruder question — when offline said "better than baseline", was online
actually better?

## Evaluate baselines on your interactions

```bash
python -m recsys_gap evaluate interactions.csv   # user,item,rating,timestamp
```

MovieLens-style headers (`userId,movieId,rating,timestamp`) work too. The
split is temporal — latest interactions are the test set — because a random
split leaks the future into training and flatters every model. Reports
NDCG, Recall, MAP, catalog coverage, exposure Gini, and mean popularity
percentile of recommendations (how hard the model leans on head items).

## What's inside

| Module | What it does |
| --- | --- |
| `gap` | Pearson/Spearman/Kendall, sign agreement, regression, verdict on past experiments |
| `metrics` | NDCG@k, Recall@k, Precision@k, MAP, hit rate, coverage, exposure Gini, popularity percentile |
| `drift` | PSI, Jensen–Shannon divergence, bucketing, Cohen's d mean shift between windows |
| `evaluate` | Offline evaluation, expected-online slate simulation, IPS / SNIPS off-policy estimation with clipping |
| `data` | CSV loading (aliases ok), temporal/random splits, seeded popularity-biased synthetic generator |
| `models` | Popularity, shrunk-mean (Bayesian average), user-CF cosine, random baselines |

As a library:

```python
from recsys_gap import Experiment, analyze_gap, psi, ips_estimate, LoggedAction

report = analyze_gap([
    Experiment("baseline", offline=0.42, online=0.031),
    Experiment("v2", offline=0.47, online=0.034),
    Experiment("v3", offline=0.54, online=0.032),
    Experiment("v4", offline=0.58, online=0.030),
], baseline="baseline")
print(report.spearman, report.verdict)
```

## Honest limits

- The demo is synthetic and the bias is deliberately strong; it shows the
  mechanism, not your effect size. Run `gap` on your own experiment history
  for that.
- IPS/SNIPS need true logging propensities and support (the target action
  must sometimes be logged). Clipping trades bias for variance; it does not
  create support you don't have.
- Four models make a thin correlation. The demo's rho is illustrative —
  the tool's verdicts get meaningful at ~8+ past experiments.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests   # 50 tests, stdlib only
# or, if you have pytest:
python -m pytest
```

MIT licensed.
