"""The student's training images must not include DAVIS frames or near-duplicates of them."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training" / "cpu_edge"
MANIFEST: dict[str, Any] = json.loads((TRAINING / "manifest.json").read_text(encoding="utf-8"))
IDS = [int(x) for x in (TRAINING / "manifest_image_ids.txt").read_text().split()]
SPLIT = json.loads((ROOT / "eval" / "davis_quality" / "split_recall.json").read_text())


def _prepare() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cpu_edge_prepare", TRAINING / "prepare_data.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_id_list_is_the_one_the_manifest_describes() -> None:
    digest = hashlib.sha256((TRAINING / "manifest_image_ids.txt").read_bytes()).hexdigest()
    assert digest == MANIFEST["images"]["ids_sha256"]
    assert len(IDS) == len(set(IDS)) == MANIFEST["images"]["count"]


def test_images_come_from_coco_train2017_under_the_allowed_licences_only() -> None:
    assert MANIFEST["images"]["source"].startswith("COCO 2017 train split")
    assert set(MANIFEST["images"]["licence_filter"]) == {"4", "5", "7", "8"}
    assert not any("NonCommercial" in v for v in MANIFEST["images"]["licence_filter"].values())
    assert [a["licence"] for a in MANIFEST["annotations"]] == ["CC BY 4.0", "CC BY 4.0"]


def test_every_dev_test_and_excluded_davis_sequence_was_compared() -> None:
    sequences = set(SPLIT["dev"]) | set(SPLIT["test"]) | set(SPLIT["excluded"])
    assert len(sequences) == 90
    assert MANIFEST["exclusion"]["davis_sequences_compared"] == len(sequences)


def test_no_kept_image_is_within_the_duplicate_distance_of_a_davis_frame() -> None:
    exclusion = MANIFEST["exclusion"]
    limit = exclusion["max_duplicate_hamming"]
    histogram = {int(k): v for k, v in exclusion["min_hamming_histogram"].items()}
    dropped = {row["image_id"] for row in exclusion["dropped"]}
    assert sum(n for d, n in histogram.items() if d <= limit) == len(dropped)
    assert sum(n for d, n in histogram.items() if d > limit) == len(IDS)
    assert dropped.isdisjoint(IDS)


def test_the_duplicate_check_catches_a_reencoded_resized_frame(tmp_path: Path) -> None:
    prepare = _prepare()
    rng = np.random.default_rng(0)
    frame = cv2.resize(rng.integers(0, 256, (12, 20, 3), dtype=np.uint8), (854, 480))
    other = cv2.resize(rng.integers(0, 256, (12, 20, 3), dtype=np.uint8), (854, 480))
    cv2.imwrite(str(tmp_path / "frame.jpg"), frame)
    cv2.imwrite(
        str(tmp_path / "copy.jpg"),
        cv2.resize(frame, (640, 360)),
        [cv2.IMWRITE_JPEG_QUALITY, 70],
    )
    cv2.imwrite(str(tmp_path / "other.jpg"), other)
    reference = np.asarray([prepare.dhash(tmp_path / "frame.jpg")], dtype=np.uint64)
    candidates = np.asarray(
        [prepare.dhash(tmp_path / "copy.jpg"), prepare.dhash(tmp_path / "other.jpg")],
        dtype=np.uint64,
    )
    copy_distance, other_distance = prepare.min_hamming(candidates, reference)
    assert copy_distance <= prepare.MAX_DUPLICATE_HAMMING
    assert other_distance > prepare.MAX_DUPLICATE_HAMMING


def test_no_manifest_image_matches_the_davis_frames_on_disk() -> None:
    """Recomputes the check where the data is present; skipped elsewhere."""
    images = ROOT / "data" / "cpu-edge" / "train2017"
    davis = ROOT / "data" / "raw" / "davis2017" / "DAVIS" / "JPEGImages" / "480p"
    if not images.is_dir() or not davis.is_dir():
        pytest.skip("training images or DAVIS frames are not on this machine")
    prepare = _prepare()
    frames = sorted(davis.glob("*/*.jpg"))[::25]
    reference = np.asarray([prepare.dhash(p) for p in frames], dtype=np.uint64)
    sample = IDS[:: max(1, len(IDS) // 300)]
    hashes = np.asarray([prepare.dhash(images / f"{i:012d}.jpg") for i in sample], dtype=np.uint64)
    assert int(prepare.min_hamming(hashes, reference).min()) > prepare.MAX_DUPLICATE_HAMMING


def _vocabulary() -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec((TRAINING / "vocabulary.py").read_text(encoding="utf-8"), namespace)
    return namespace


def test_unseen_names_are_not_training_names() -> None:
    vocabulary = _vocabulary()
    assert set(vocabulary["UNSEEN"]).isdisjoint(vocabulary["TRAIN_NAMES"])
    assert MANIFEST["supervision"]["names"]["unseen"] == vocabulary["UNSEEN"]


def test_supervision_is_recorded_with_its_sources() -> None:
    supervision = MANIFEST["supervision"]
    boxes = supervision["boxes"]
    assert boxes["coco_human"] > 0 and boxes["lvis_human"] > 0 and boxes["teacher_kept"] > 0
    names = supervision["names"]
    teacher_only = len(names["distilled_teacher_only"])
    assert names["distilled_with_lvis_human_boxes"] + teacher_only == names["distilled"]


def test_no_lvis_category_of_an_unseen_name_can_be_mapped_to_a_trained_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(TRAINING))
    spec = importlib.util.spec_from_file_location("cpu_edge_merge", TRAINING / "merge_labels.py")
    assert spec is not None and spec.loader is not None
    merge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge)
    categories = [
        {"id": 1, "name": "deer", "synonyms": ["deer"]},
        {"id": 2, "name": "hog", "synonyms": ["hog", "pig"]},
        {"id": 3, "name": "camel", "synonyms": ["camel"]},
    ]
    assert merge.map_names(["pig", "camel"], categories) == {"pig": [2], "camel": [3]}
    assert merge.map_names(["deer"], categories) == {"deer": [1]}
    with pytest.raises(ValueError, match="several LVIS categories"):
        merge.map_names(
            ["stag"], [{"id": i, "name": n, "synonyms": ["stag"]} for i, n in ((1, "a"), (2, "b"))]
        )
