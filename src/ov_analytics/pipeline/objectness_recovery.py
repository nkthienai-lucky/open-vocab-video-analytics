"""Admission of low-score open-vocabulary detections based on the detector's objectness score.

OWLv2's class score is a poor test of "is there an object here": most objects it localises score
under the tracker's spawn threshold. Its objectness head is a much better one, so it decides what
a low-score box is allowed to do. The tracker itself is unchanged; a box is promoted by raising
the score it is fed to the tracker with.
"""

from __future__ import annotations

from collections.abc import Sequence

from cv_edge_sdk.tracking.tracker import UnifiedTrackerConfig

from ov_analytics.schemas import ObjectnessRecoveryConfig, OpenVocabDetection


def admit_detections(
    detections: Sequence[OpenVocabDetection],
    config: ObjectnessRecoveryConfig,
    tracker: UnifiedTrackerConfig,
) -> list[OpenVocabDetection]:
    """Return the detections to hand to the tracker, with promoted scores where applicable.

    A box at or above `tracker.conf_low` is always kept and its score is never lowered. A box
    between `score_floor` and `conf_low` is kept only with enough objectness, and then at
    `conf_low`: it can extend an existing track but not start one. The most object-like boxes of
    the frame are raised just above the spawn threshold, under `fast_confirm_conf`, so they start a
    tentative track that still has to persist across keyframes before it is emitted.
    """
    if not config.enabled:
        return list(detections)

    candidates = [
        det
        for det in detections
        if det.conf >= tracker.conf_low
        or (
            det.objectness is not None
            and det.conf >= config.score_floor
            and det.objectness >= config.sustain_objectness
        )
    ]
    best = max((d.objectness for d in candidates if d.objectness is not None), default=0.0)
    spawn_conf = max(tracker.activation_thres, tracker.high_conf) + 0.02
    if tracker.fast_confirm_conf is not None:
        spawn_conf = min(spawn_conf, tracker.fast_confirm_conf - 0.01)

    admitted: list[OpenVocabDetection] = []
    for det in candidates:
        conf = det.conf
        if (
            det.objectness is not None
            and conf >= config.score_floor
            and det.objectness >= config.spawn_objectness
            and det.objectness >= config.spawn_relative_objectness * best
        ):
            conf = max(conf, spawn_conf)
        else:
            conf = max(conf, tracker.conf_low)
        admitted.append(det if conf == det.conf else det.model_copy(update={"conf": conf}))
    return admitted
