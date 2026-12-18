"""Dropping low-score detections that a distractor name explains better than the prompt.

OWLv2 reports, for every box, how far the prompt's logit is above the best logit among a pool of
distractor names that were scored in the same class head (`OpenVocabDetection.margin`, see
`ov_analytics.adapters.vocab_competition`). A box on a wall that scores 0.15 for "dog" scores
higher for "wall", so its margin is negative. Only boxes under `scope` are judged: a box at or
above the tracker's spawn threshold is believed as it is. A detector that reports no margin is
never filtered, and the class score of every box that stays is untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

from ov_analytics.schemas import OpenVocabDetection, VocabCompetitionConfig


def apply_vocab_competition(
    detections: Sequence[OpenVocabDetection], config: VocabCompetitionConfig
) -> list[OpenVocabDetection]:
    """The detections that survive competition with the distractor names."""
    if not config.enabled:
        return list(detections)
    return [
        det
        for det in detections
        if det.margin is None or det.conf >= config.scope or det.margin >= config.margin
    ]
