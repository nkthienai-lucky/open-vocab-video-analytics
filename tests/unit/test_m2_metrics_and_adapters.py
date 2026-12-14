"""Unit and property tests for M2 LVIS/Retrieval metrics and adapter contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError
from hypothesis import given, settings
from hypothesis import strategies as st

from ov_analytics.adapters import (
    BaseEmbeddingEncoder,
    BaseOpenVocabGrounder,
    GroundingDinoAdapter,
    Owlv2Adapter,
    Siglip2Encoder,
)
from ov_analytics.eval_metrics import (
    LvisAnnotation,
    LvisCategory,
    LvisImageInfo,
    LvisPrediction,
    compute_lvis_ap,
    compute_recall_at_k,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
from ov_analytics.schemas import NaturalLanguageQuery


def test_lvis_federated_ap_exact_match_and_buckets() -> None:
    cats = [
        LvisCategory(id=1, name="rare_item", frequency="r", image_count=3),
        LvisCategory(id=2, name="common_item", frequency="c", image_count=40),
        LvisCategory(id=3, name="freq_item", frequency="f", image_count=200),
    ]
    imgs = [
        LvisImageInfo(
            id=10,
            pos_category_ids=frozenset({1, 2}),
            neg_category_ids=frozenset({3}),
            not_exhaustive_category_ids=frozenset(),
        ),
        LvisImageInfo(
            id=20,
            pos_category_ids=frozenset({3}),
            neg_category_ids=frozenset(),
            # Category 1 is neither pos nor neg on image 20 -> prediction ignored under LVIS rules!
            not_exhaustive_category_ids=frozenset({3}),
        ),
    ]
    anns = [
        LvisAnnotation(image_id=10, category_id=1, bbox_xywh=(10.0, 10.0, 40.0, 40.0)),
        LvisAnnotation(image_id=10, category_id=2, bbox_xywh=(60.0, 60.0, 30.0, 30.0)),
        LvisAnnotation(image_id=20, category_id=3, bbox_xywh=(5.0, 5.0, 20.0, 20.0)),
    ]
    preds = [
        LvisPrediction(image_id=10, category_id=1, bbox_xyxy=(10.0, 10.0, 50.0, 50.0), score=0.95),
        # Unannotated image 20 for cat 1 -> ignored by federated eval (no FP penalty!)
        LvisPrediction(image_id=20, category_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0), score=0.90),
        LvisPrediction(image_id=10, category_id=2, bbox_xyxy=(60.0, 60.0, 90.0, 90.0), score=0.85),
        LvisPrediction(image_id=20, category_id=3, bbox_xyxy=(5.0, 5.0, 25.0, 25.0), score=0.80),
        # Extra unmatched prediction on not_exhaustive image 20 for cat 3 -> ignored (no FP!)
        LvisPrediction(
            image_id=20, category_id=3, bbox_xyxy=(100.0, 100.0, 120.0, 120.0), score=0.7
        ),
    ]

    res = compute_lvis_ap(
        categories=cats,
        images=imgs,
        annotations=anns,
        predictions=preds,
    )
    assert res.num_evaluated_categories == 3
    assert res.ap == pytest.approx(1.0)
    assert res.ap_rare == pytest.approx(1.0)
    assert res.ap_common == pytest.approx(1.0)
    assert res.ap_frequent == pytest.approx(1.0)


def test_lvis_negative_fp_crowd_ignore_and_empty() -> None:
    cats = [LvisCategory(id=1, name="cat", frequency="f", image_count=150)]
    imgs = [
        LvisImageInfo(
            id=1,
            pos_category_ids=frozenset({1}),
            neg_category_ids=frozenset(),
            not_exhaustive_category_ids=frozenset(),
        ),
        LvisImageInfo(
            id=2,
            pos_category_ids=frozenset(),
            neg_category_ids=frozenset({1}),
            not_exhaustive_category_ids=frozenset(),
        ),
    ]
    anns = [
        LvisAnnotation(image_id=1, category_id=1, bbox_xywh=(10.0, 10.0, 20.0, 20.0)),
        LvisAnnotation(
            image_id=1, category_id=1, bbox_xywh=(50.0, 50.0, 20.0, 20.0), is_crowd=True
        ),
    ]
    preds = [
        # Verified negative image 2 -> FP with highest score cuts precision in half!
        LvisPrediction(image_id=2, category_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0), score=0.99),
        # Crowd box match -> ignored (neither TP nor FP)
        LvisPrediction(image_id=1, category_id=1, bbox_xyxy=(50.0, 50.0, 70.0, 70.0), score=0.90),
        # True positive
        LvisPrediction(image_id=1, category_id=1, bbox_xyxy=(10.0, 10.0, 30.0, 30.0), score=0.80),
    ]
    res = compute_lvis_ap(categories=cats, images=imgs, annotations=anns, predictions=preds)
    assert res.num_evaluated_categories == 1
    assert res.ap == pytest.approx(0.5)

    empty = compute_lvis_ap(categories=cats, images=imgs, annotations=[], predictions=preds)
    assert empty.num_evaluated_categories == 0
    assert empty.ap == 0.0
    assert empty.ap_rare is None


@given(
    x=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    w=st.floats(min_value=5.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=5.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_lvis_ap_invariant_perfect_vs_disjoint_hypothesis(
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    cats = [LvisCategory(id=1, name="obj", frequency="r")]
    imgs = [LvisImageInfo(id=1, pos_category_ids=frozenset({1}))]
    anns = [LvisAnnotation(image_id=1, category_id=1, bbox_xywh=(x, y, w, h))]

    perfect = compute_lvis_ap(
        categories=cats,
        images=imgs,
        annotations=anns,
        predictions=[
            LvisPrediction(image_id=1, category_id=1, bbox_xyxy=(x, y, x + w, y + h), score=0.9)
        ],
    )
    assert perfect.ap == pytest.approx(1.0)

    disjoint = compute_lvis_ap(
        categories=cats,
        images=imgs,
        annotations=anns,
        predictions=[
            LvisPrediction(
                image_id=1,
                category_id=1,
                bbox_xyxy=(x + w + 50.0, y + h + 50.0, x + w + 70.0, y + h + 70.0),
                score=0.9,
            )
        ],
    )
    assert disjoint.ap == pytest.approx(0.0)


def test_retrieval_recall_at_k() -> None:
    recalls = compute_recall_at_k(
        ranked_labels_per_query=[["dog", "cat", "car"], ["bus", "train", "bike"]],
        target_labels_per_query=["dog", "train"],
        ks=(1, 2, 5),
    )
    assert recalls[1] == pytest.approx(0.5)
    assert recalls[2] == pytest.approx(1.0)
    assert recalls[5] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        compute_recall_at_k([], [])


def test_m2_adapters_protocol_validation_and_multi_hot_shedding(tmp_path: Path) -> None:
    gov = VramBudgetGovernor()
    dino = GroundingDinoAdapter(governor=gov)
    owl = Owlv2Adapter(governor=gov)
    siglip = Siglip2Encoder(governor=gov)

    assert isinstance(dino, BaseOpenVocabGrounder)
    assert isinstance(owl, BaseOpenVocabGrounder)
    assert isinstance(siglip, BaseEmbeddingEncoder)
    assert siglip.dim == 768
    assert not dino.is_loaded
    assert not owl.is_loaded
    assert not siglip.is_loaded

    # Multiple adapters registered on "hot" must all survive eviction without overwriting.
    assert gov.evict_tier("hot")

    dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
    for grounder in (dino, owl):
        with pytest.raises(AppError) as exc_p:
            grounder.ground(dummy_img, ["   "])
        assert exc_p.value.code_str == "CV_GROUND_003"

        with pytest.raises(AppError) as exc_t:
            grounder.ground(dummy_img, ["cat"], score_threshold=1.5)
        assert exc_t.value.code_str == "CV_GROUND_003"

    assert siglip.encode_crops([]).shape == (0, 768)
    assert siglip.encode_text([]).shape == (0, 768)

    with pytest.raises(AppError) as exc_q:
        siglip.encode_text(["   "])
    assert exc_q.value.code_str == "CV_QUERY_001"

    idx = SemanticVideoIndex(tmp_path / "cal.db", embedding_dim=768, gallery_backend="python")
    try:
        idx.set_calibration(12.5, -3.0)
        vec = np.ones((768,), dtype=np.float32)
        idx.upsert_observation(
            track_id=1,
            cam_id="cam0",
            class_label="obj",
            frame_idx=0,
            ts_ms=0,
            bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
            conf=0.9,
            embedding=vec,
        )
        matches = idx.query(NaturalLanguageQuery(query_text="obj", top_k=1), vec)
        assert len(matches) == 1
        assert matches[0].calibrated_score > 0.99
    finally:
        idx.close()
