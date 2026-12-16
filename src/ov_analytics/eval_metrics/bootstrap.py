"""Seeded cluster bootstrap for benchmark confidence intervals.

Benchmark units (queries, frames) from the same video are correlated, so resampling is done over
clusters (videos, or the set of videos a query targets), not over individual units.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np


def _group[T](units: Sequence[tuple[str, T]]) -> dict[str, list[T]]:
    groups: dict[str, list[T]] = {}
    for cluster, value in units:
        groups.setdefault(cluster, []).append(value)
    return groups


def cluster_bootstrap_ci[T](
    units: Sequence[tuple[str, T]],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile CI of `statistic` under resampling of clusters with replacement.

    `units` is a sequence of `(cluster_id, value)`. Returns None with fewer than two clusters,
    where a cluster bootstrap says nothing.
    """
    groups = _group(units)
    keys = sorted(groups)
    if len(keys) < 2:
        return None
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample: list[T] = []
        for k in rng.integers(0, len(keys), size=len(keys)):
            sample.extend(groups[keys[int(k)]])
        stats[b] = statistic(sample)
    tail = 50.0 * (1.0 - confidence)
    lo, hi = np.percentile(stats, [tail, 100.0 - tail])
    return float(lo), float(hi)


def paired_cluster_bootstrap_ci[T](
    before: Mapping[str, tuple[str, T]],
    after: Mapping[str, tuple[str, T]],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile CI of `statistic(after) - statistic(before)`, resampling both runs together.

    Both mappings are `unit_id -> (cluster_id, value)` and must cover the same units, so each
    bootstrap replicate compares the two runs on identical videos.
    """
    if before.keys() != after.keys():
        raise ValueError("paired bootstrap needs the same units in both runs")
    pairs: list[tuple[str, tuple[T, T]]] = []
    for unit in sorted(before):
        cluster, b_val = before[unit]
        a_cluster, a_val = after[unit]
        if cluster != a_cluster:
            raise ValueError(f"unit {unit!r} changed cluster: {cluster!r} -> {a_cluster!r}")
        pairs.append((cluster, (b_val, a_val)))

    def delta(sample: Sequence[tuple[T, T]]) -> float:
        return statistic([p[1] for p in sample]) - statistic([p[0] for p in sample])

    return cluster_bootstrap_ci(pairs, delta, n_boot=n_boot, seed=seed, confidence=confidence)
