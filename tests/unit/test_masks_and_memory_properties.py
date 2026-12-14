"""Hypothesis property tests for MaskRLE, J&F metrics, and BoundedMemoryBankPolicy."""

from __future__ import annotations

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError
from hypothesis import given, settings
from hypothesis import strategies as st

from ov_analytics.masks.memory_policy import BoundedMemoryBankPolicy
from ov_analytics.masks.rle import (
    compute_j_and_f,
    decode_mask_rle,
    encode_mask_rle,
)


@st.composite
def binary_masks(draw: st.DrawFn) -> np.ndarray:
    h = draw(st.integers(min_value=1, max_value=64))
    w = draw(st.integers(min_value=1, max_value=64))
    flat = draw(st.lists(st.booleans(), min_size=h * w, max_size=h * w))
    return np.asarray(flat, dtype=np.uint8).reshape((h, w))


@given(mask=binary_masks())
@settings(max_examples=80, deadline=None)
def test_mask_rle_roundtrip_lossless(mask: np.ndarray) -> None:
    rle = encode_mask_rle(mask)
    decoded = decode_mask_rle(rle)
    assert decoded.dtype == np.uint8
    assert decoded.shape == mask.shape
    np.testing.assert_array_equal(decoded, mask)


@given(mask=binary_masks())
@settings(max_examples=60, deadline=None)
def test_j_and_f_metric_invariants(mask: np.ndarray) -> None:
    j_self, f_self, jf_self = compute_j_and_f(mask, mask)
    assert j_self == 1.0
    assert f_self == 1.0
    assert jf_self == 1.0

    inv = 1 - mask
    j_disjoint, f_disjoint, jf_disjoint = compute_j_and_f(mask, inv)
    assert j_disjoint == 0.0
    assert 0.0 <= f_disjoint <= 1.0
    assert 0.0 <= jf_disjoint <= 1.0


def test_mask_edge_cases_all_ones_1x1_and_validation() -> None:
    one = np.ones((1, 1), dtype=np.uint8)
    j, f, jf = compute_j_and_f(one, one)
    assert (j, f, jf) == (1.0, 1.0, 1.0)

    all_ones = np.ones((16, 16), dtype=np.uint8)
    assert compute_j_and_f(all_ones, all_ones) == (1.0, 1.0, 1.0)

    with pytest.raises(AppError) as exc_info:
        encode_mask_rle(np.zeros((2, 2, 1), dtype=np.uint8))
    assert exc_info.value.code_str == "CV_MASK_002"

    with pytest.raises(AppError) as exc_nan:
        encode_mask_rle(np.array([[1.0, float("nan")], [0.0, 0.0]]))
    assert exc_nan.value.code_str == "CV_MASK_002"

    # Spatially disjoint non-empty boundaries must return F=0.0 cleanly (P+R == 0.0 guard).
    m1 = np.zeros((64, 64), dtype=np.uint8)
    m2 = np.zeros((64, 64), dtype=np.uint8)
    m1[2:8, 2:8] = 1
    m2[50:58, 50:58] = 1
    assert compute_j_and_f(m1, m2) == (0.0, 0.0, 0.0)

    # pin_first_seed=False replaces oldest seed when capacity is full.
    pol_replace = BoundedMemoryBankPolicy(
        max_pinned_seed_frames=1,
        max_recent_frames=3,
        max_total_entries=4,
        pin_first_seed=False,
    )
    pol_replace.record_frame(0, is_seed=True)
    res_new_seed = pol_replace.record_frame(50, is_seed=True)
    assert res_new_seed.evicted_frames == (0,)
    assert pol_replace.seed_frames == (50,)


def test_bounded_memory_bank_long_stream_10k_frames_and_seed_invariants() -> None:
    policy = BoundedMemoryBankPolicy(
        max_pinned_seed_frames=2,
        max_recent_frames=6,
        max_total_entries=8,
        pin_first_seed=True,
    )

    # Frame 0 is seed anchor.
    res0 = policy.record_frame(0, is_seed=True)
    assert res0.evicted_frames == ()

    # Re-recording seed 0 with is_seed=False must NEVER demote it.
    for frame_idx in range(0, 10_000):
        is_seed = frame_idx in (0, 50, 200)
        res = policy.record_frame(frame_idx, is_seed=is_seed)
        assert len(policy) <= policy.max_total_entries
        assert 0 not in res.evicted_frames
        assert 0 in policy.seed_frames

    # Adding a 2nd seed after recent window is full still respects max_total_entries!
    policy2 = BoundedMemoryBankPolicy(
        max_pinned_seed_frames=2,
        max_recent_frames=6,
        max_total_entries=7,
    )
    policy2.record_frame(0, is_seed=True)
    for f in range(1, 7):
        policy2.record_frame(f, is_seed=False)
    assert len(policy2) == 7
    res_seed2 = policy2.record_frame(100, is_seed=True)
    assert len(policy2) <= 7
    assert res_seed2.evicted_frames == (1,)
    assert policy2.seed_frames == (0, 100)


@given(
    events=st.lists(
        st.tuples(st.integers(min_value=0, max_value=500), st.booleans()),
        min_size=1,
        max_size=150,
    )
)
@settings(max_examples=60, deadline=None)
def test_bounded_memory_bank_hypothesis_invariant(events: list[tuple[int, bool]]) -> None:
    policy = BoundedMemoryBankPolicy(
        max_pinned_seed_frames=2,
        max_recent_frames=5,
        max_total_entries=6,
        pin_first_seed=True,
    )
    first_seed: int | None = None
    for frame_idx, is_seed in events:
        if is_seed and first_seed is None:
            first_seed = frame_idx
        res = policy.record_frame(frame_idx, is_seed=is_seed)
        assert len(policy) <= 6
        if first_seed is not None:
            assert first_seed in policy.seed_frames
            assert first_seed not in res.evicted_frames
