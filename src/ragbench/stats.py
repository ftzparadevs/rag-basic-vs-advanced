"""Paired bootstrap over queries: is pipeline B really better than A, or is it noise?

Both pipelines are scored on the same queries, so we resample query indices (not each
pipeline separately) and look at the distribution of the mean difference (Efron & Tibshirani;
Sakai 2006 for IR evaluation)."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(a: list[float], b: list[float], n: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Mean of b - a, its 95% percentile interval, and a two-sided p-value."""
    x = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if x.size == 0:
        raise ValueError("no paired scores")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Share of resamples on the other side of zero, doubled; floored at 1/n and capped at 1
    # (with 0/1 scores many resamples land exactly on zero and count in both tails).
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p": float(min(1.0, max(2 * tail, 1 / n)))}
