"""CPU tests for the full-vocabulary LVIS evaluation path (no oracle candidate classes)."""

from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.eval_metrics.lvis_full_vocab import select_topk_detections


def test_select_topk_applies_threshold_per_class_nms_and_image_cap() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 11.0, 51.0, 51.0],  # near-duplicate of box 0
            [100.0, 100.0, 160.0, 160.0],
            [200.0, 200.0, 260.0, 260.0],
        ]
    )
    scores = np.array(
        [
            [0.90, 0.40, 0.0001],
            [0.80, 0.70, 0.0001],
            [0.60, 0.0001, 0.02],
            [0.0001, 0.0001, 0.01],
        ]
    )
    out = select_topk_detections(boxes, scores, score_threshold=0.001, nms_iou=0.5, max_dets=300)

    # Class 0 loses box 1 to NMS; class 1 keeps only box 1; NMS never crosses classes.
    assert list(zip(out.class_indices.tolist(), out.scores.tolist(), strict=True)) == [
        (0, 0.90),
        (1, 0.70),
        (0, 0.60),
        (2, 0.02),
        (2, 0.01),
    ]
    np.testing.assert_allclose(out.boxes_xyxy[1], boxes[1])

    capped = select_topk_detections(boxes, scores, score_threshold=0.001, nms_iou=0.5, max_dets=2)
    assert capped.scores.tolist() == [0.90, 0.70]

    none = select_topk_detections(boxes, scores, score_threshold=0.99, nms_iou=0.5, max_dets=300)
    assert none.scores.size == 0 and none.boxes_xyxy.shape == (0, 4)


def test_select_topk_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="scores"):
        select_topk_detections(
            np.zeros((3, 4)), np.zeros((2, 5)), score_threshold=0.0, nms_iou=0.5, max_dets=300
        )


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self.arr = np.asarray(arr)

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self.arr[key])

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.arr.astype(np.float32))

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
def test_score_vocabulary_scores_every_prompt_independent_of_chunking(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = __import__("contextlib").nullcontext  # type: ignore[attr-defined]
    fake_torch.sigmoid = lambda t: _FakeTensor(1.0 / (1.0 + np.exp(-t.arr)))  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    prompts = [f"class {i}" for i in range(17)]
    logit_of = {p: float(i) / 4.0 - 2.0 for i, p in enumerate(prompts)}
    chunk_sizes_seen: list[int] = []

    def _class_predictor(
        image_feats: Any, query_embeds: list[str], query_mask: Any
    ) -> tuple[_FakeTensor, None]:
        _ = (image_feats, query_mask)
        row = np.array([logit_of[p] for p in query_embeds])
        return _FakeTensor(np.tile(row, (1, 2, 1))), None

    def _text_features(chunk: Sequence[str]) -> tuple[list[str], None]:
        chunk_sizes_seen.append(len(chunk))
        return list(chunk), None

    adapter = Owlv2Adapter(device="cpu", max_prompts_per_call=chunk_size)
    adapter._model = types.SimpleNamespace(class_predictor=_class_predictor)
    adapter._processor = types.SimpleNamespace()
    # Two predicted boxes, cxcywh normalised to the padded square of side max(h, w) = 200.
    pred_boxes = _FakeTensor(np.array([[[0.25, 0.25, 0.20, 0.10], [0.95, 0.45, 0.20, 0.20]]]))
    monkeypatch.setattr(adapter, "_get_cached_text_features", _text_features)
    monkeypatch.setattr(
        adapter, "_run_vision_tensor_locked", lambda **_kw: (_FakeTensor(np.zeros(1)), pred_boxes)
    )

    boxes, scores = adapter.score_vocabulary(np.zeros((100, 200, 3), dtype=np.uint8), prompts)

    expected = 1.0 / (1.0 + np.exp(-np.array([logit_of[p] for p in prompts])))
    assert scores.shape == (2, 17)
    np.testing.assert_allclose(scores, np.tile(expected, (2, 1)), rtol=1e-6)
    np.testing.assert_allclose(boxes, [[30.0, 40.0, 70.0, 60.0], [170.0, 70.0, 200.0, 100.0]])
    assert sum(chunk_sizes_seen) == 17 and max(chunk_sizes_seen) <= chunk_size


def test_bench_refuses_to_overwrite_an_existing_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from eval import bench_m2_grounding_siglip2 as bench

    def _must_not_run(_path: Path) -> Path:
        raise AssertionError("benchmark work started despite an existing output file")

    existing = tmp_path / "committed.json"
    existing.write_text("original", encoding="utf-8")
    monkeypatch.setattr(bench, "_ensure_lvis_val_json", _must_not_run)
    monkeypatch.setattr(sys, "argv", ["bench", "--vocab", "full", "--out", str(existing)])

    with pytest.raises(SystemExit):
        bench.main()
    assert "will not be overwritten" in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("vocab", ["full", "oracle-matched"])
def test_full_and_oracle_matched_modes_differ_only_in_prompted_categories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vocab: str
) -> None:
    import cv2

    from eval import bench_m2_grounding_siglip2 as bench
    from ov_analytics.eval_metrics import LvisAnnotation, LvisCategory, LvisImageInfo

    cats = {i: LvisCategory(id=i, name=f"thing_{i}", frequency="f") for i in range(1, 61)}
    images = [LvisImageInfo(id=7, pos_category_ids=frozenset({3}), neg_category_ids=frozenset({5}))]
    annotations = [LvisAnnotation(image_id=7, category_id=3, bbox_xywh=(10.0, 10.0, 20.0, 20.0))]
    img_path = tmp_path / "7.png"
    cv2.imwrite(str(img_path), np.full((64, 64, 3), 9, dtype=np.uint8))

    calls: list[list[str]] = []

    class _FakeAdapter:
        model_id = "fake"
        last_peak_vram_mb = None

        def __init__(self, **_kw: Any) -> None:
            pass

        def score_vocabulary(
            self, _frame: np.ndarray, prompts: Sequence[str]
        ) -> tuple[np.ndarray, np.ndarray]:
            calls.append(list(prompts))
            scores = np.array([[0.9 if p == "thing 3" else 0.0 for p in prompts]])
            return np.array([[10.0, 10.0, 30.0, 30.0]]), scores

        def unload(self) -> None:
            pass

    monkeypatch.setattr(bench, "Owlv2Adapter", _FakeAdapter)
    out = bench._bench_owlv2_full_vocab(
        cats=cats,
        images=images,
        image_paths={7: img_path},
        annotations=annotations,
        governor=types.SimpleNamespace(evict_tier=lambda _t: None),  # type: ignore[arg-type]
        probe=types.SimpleNamespace(used_vram_mb=lambda: 0),  # type: ignore[arg-type]
        score_threshold=0.001,
        nms_iou=0.5,
        max_dets=300,
        chunk_size=64,
        vocab=vocab,
        seed=42,
    )

    per_image = calls[-1]
    if vocab == "full":
        assert len(per_image) == 60
    else:
        assert len(per_image) == 20
        assert per_image[:2] == ["thing 3", "thing 5"]  # positives, then negatives
    assert out["vocabulary"] == vocab
    assert out["mean_prompted_categories_per_image"] == len(per_image)
    # The category id mapping survives the per-image prompt subset.
    assert out["ap"] == pytest.approx(1.0)
