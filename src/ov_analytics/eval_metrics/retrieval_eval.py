"""Retrieval Recall@K evaluator for natural-language video indexing."""

from __future__ import annotations

from collections.abc import Sequence


def compute_recall_at_k(
    ranked_labels_per_query: Sequence[Sequence[str]],
    target_labels_per_query: Sequence[str],
    *,
    ks: Sequence[int] = (1, 5),
) -> dict[int, float]:
    """Compute Recall@K across queries given ordered retrieved class labels."""
    if not ranked_labels_per_query:
        raise ValueError("ranked_labels_per_query must not be empty")
    if len(ranked_labels_per_query) != len(target_labels_per_query):
        raise ValueError(
            f"Length mismatch: {len(ranked_labels_per_query)} vs {len(target_labels_per_query)}"
        )
    valid_ks: list[int] = []
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Each k in ks must be positive int, got {k!r}")
        valid_ks.append(k)

    total = len(target_labels_per_query)
    hits: dict[int, int] = {k: 0 for k in valid_ks}
    for ranked, target in zip(ranked_labels_per_query, target_labels_per_query, strict=True):
        for k in valid_ks:
            if target in ranked[:k]:
                hits[k] += 1

    return {k: hits[k] / float(total) for k in valid_ks}
