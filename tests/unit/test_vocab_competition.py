"""Vocabulary competition: the distractor pool, who may compete, and what the pipeline drops."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from pydantic import ValidationError

from eval.davis_quality_common import FixedLagGrounder
from ov_analytics.adapters import vocab_competition as vc
from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.owlv2_fast import FastGroundingOutput
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline, hot_path
from ov_analytics.pipeline.multi_stream import BatchedGrounderProxy
from ov_analytics.pipeline.vocab_competition import apply_vocab_competition
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig, VocabCompetitionConfig

BOX = (100.0, 100.0, 220.0, 240.0)
ON = VocabCompetitionConfig(enabled=True)


def _det(conf: float, margin: float | None, label: str = "a dog") -> OpenVocabDetection:
    return OpenVocabDetection(xyxy=BOX, conf=conf, label=label, prompt_index=0, margin=margin)


def _names(pool: vc.DistractorPool, excluded: np.ndarray) -> set[str]:
    return {pool.names[i] for i in np.nonzero(excluded)[0]}


# --- the pool -------------------------------------------------------------------------------


def test_the_full_pool_is_every_lvis_category_plus_the_stuff_words() -> None:
    pool = vc.load_pool("full")
    assert len(pool) == 1203 + 67
    assert {"wall", "grass", "road"} <= set(pool.names)
    assert len(pool.names) == len(pool.spellings) == len(pool.hypernyms) == len(pool.words)


def test_subsets_are_reproducible_and_differ_by_seed() -> None:
    first, again, other = (vc.load_pool(f"subset600:{s}") for s in (0, 0, 1))
    assert first.names == again.names
    assert first.names != other.names
    assert len(first) == len(other) == vc.SUBSET_SIZE + 67
    assert set(first.names[-67:]) == set(vc.load_pool("full").names[-67:])


def test_subset_rows_index_the_full_pool() -> None:
    full, subset = vc.load_pool("full"), vc.load_pool("subset600:3")
    assert [full.names[i] for i in vc.full_pool_rows("subset600:3")] == list(subset.names)


@pytest.mark.parametrize("spec", ["", "half", "subset600:", "subset600:x"])
def test_an_unknown_pool_is_refused(spec: str) -> None:
    with pytest.raises(ValueError):
        vc.load_pool(spec)


# --- who must not compete -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompts", "removed", "kept"),
    [
        (["a man"], {"person"}, {"dog", "wall"}),  # synonym through an LVIS spelling
        (["a dog"], {"dog", "bulldog", "puppy", "dalmatian"}, {"cat", "wall", "horse"}),
        (["a bulldog"], {"dog", "bulldog"}, {"cat"}),  # hypernym of a matched category
        (["a microwave oven"], {"microwave oven", "oven"}, {"dog"}),  # shares a word
        (["the wall"], {"wall", "brick wall", "stone wall"}, {"dog", "grass"}),  # stuff word
        (["A  Dog "], {"dog"}, {"cat"}),  # case, spacing and article
    ],
)
def test_prompts_exclude_their_own_synonyms_hyponyms_hypernyms_and_word_matches(
    prompts: list[str], removed: set[str], kept: set[str]
) -> None:
    pool = vc.load_pool("full")
    excluded = _names(pool, vc.excluded_by_name(pool, prompts))
    assert removed <= excluded
    assert not kept & excluded


def test_a_prompt_that_matches_nothing_excludes_nothing_by_name() -> None:
    pool = vc.load_pool("full")
    assert not vc.excluded_by_name(pool, ["a xyzzyplugh"]).any()
    assert not vc.excluded_by_name(pool, []).any()


def test_similarity_excludes_neighbours_at_the_threshold_and_above() -> None:
    bank = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    prompt = np.array([[1.0, 0.0]], dtype=np.float32)
    assert vc.excluded_by_similarity(bank, prompt, 0.8).tolist() == [True, True, False]
    assert vc.excluded_by_similarity(bank, prompt, 0.81).tolist() == [True, False, False]
    assert not vc.excluded_by_similarity(bank, prompt[:0], 0.5).any()


# --- the per-revision cache -----------------------------------------------------------------


def test_encoded_pools_round_trip_through_the_cache(tmp_path: Path) -> None:
    embeds = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert vc.load_cached_embeddings("k", tmp_path) is None
    vc.store_cached_embeddings("k", embeds, tmp_path)
    np.testing.assert_array_equal(vc.load_cached_embeddings("k", tmp_path), embeds)
    assert [p.name for p in tmp_path.iterdir()] == ["k.npy"]


def test_a_corrupt_cache_file_is_a_miss(tmp_path: Path) -> None:
    (tmp_path / "k.npy").write_bytes(b"not an array")
    assert vc.load_cached_embeddings("k", tmp_path) is None


def test_an_unwritable_cache_is_not_an_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    vc.store_cached_embeddings("k", np.zeros((1, 1)), blocker / "sub")


def test_the_cache_key_follows_the_pool_the_encoder_revision_and_the_templates() -> None:
    full, subset = vc.load_pool("full"), vc.load_pool("subset600:0")
    base = vc.embedding_cache_key(full, model_id="m", revision="r1", templates=("a {}",))
    assert base == vc.embedding_cache_key(full, model_id="m", revision="r1", templates=("a {}",))
    for changed in (
        vc.embedding_cache_key(subset, model_id="m", revision="r1", templates=("a {}",)),
        vc.embedding_cache_key(full, model_id="other", revision="r1", templates=("a {}",)),
        vc.embedding_cache_key(full, model_id="m", revision="r2", templates=("a {}",)),
        vc.embedding_cache_key(full, model_id="m", revision="r1", templates=("b {}",)),
    ):
        assert changed != base


def test_the_exclusion_cache_is_bounded_and_thread_safe() -> None:
    cache = vc.ExclusionCache(capacity=4)

    def work(base: int) -> None:
        for i in range(200):
            cache.put((str(base), str(i)), i)
            cache.get((str(base), str(i // 2)))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(cache._items) <= 4


# --- what the pipeline drops ----------------------------------------------------------------


def test_competition_is_off_unless_asked_for() -> None:
    assert VocabCompetitionConfig().enabled is False
    dets = [_det(0.12, -3.0)]
    assert apply_vocab_competition(dets, VocabCompetitionConfig()) == dets


@pytest.mark.parametrize(
    ("conf", "margin", "kept"),
    [
        (0.12, -0.01, False),  # a distractor wins
        (0.12, 0.0, True),  # the prompt wins or ties
        (0.12, 2.5, True),
        (0.2999, -5.0, False),
        (0.30, -5.0, True),  # at the scope boundary a box is believed
        (0.80, -5.0, True),
        (0.12, None, True),  # no margin reported: not judged
    ],
)
def test_only_boxes_under_the_scope_lose_to_a_distractor(
    conf: float, margin: float | None, kept: bool
) -> None:
    out = apply_vocab_competition([_det(conf, margin)], ON)
    assert bool(out) is kept
    if kept:
        assert out[0].conf == conf


def test_margin_and_scope_are_configurable() -> None:
    cfg = VocabCompetitionConfig(enabled=True, margin=1.0, scope=0.2)
    assert apply_vocab_competition([_det(0.15, 0.5)], cfg) == []
    assert apply_vocab_competition([_det(0.15, 1.5)], cfg) != []
    assert apply_vocab_competition([_det(0.25, -9.0)], cfg) != []
    with pytest.raises(ValidationError):
        VocabCompetitionConfig(scope=1.5)


def test_margin_is_optional_and_bounded() -> None:
    assert OpenVocabDetection(xyxy=BOX, conf=0.5, label="x", prompt_index=0).margin is None
    with pytest.raises(ValidationError):
        _det(0.5, 1e9)


# --- the pipeline wiring --------------------------------------------------------------------


class _Grounder:
    estimated_vram_mb = 0

    def __init__(self, detections: list[OpenVocabDetection]) -> None:
        self.detections = detections
        self.enabled = 0

    def enable_vocab_competition(self) -> None:
        self.enabled += 1

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        return [d for d in self.detections if d.conf >= score_threshold]


class _Encoder:
    estimated_vram_mb = 0
    dim = 4

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(crops_bgr), 1))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(texts), 1))


class _PlainGrounder:
    """A grounder that knows nothing about competition, like every detector but OWLv2."""

    estimated_vram_mb = 0

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        return [_det(0.2, None)]


def _config(enabled: bool) -> PipelineConfig:
    return PipelineConfig.for_open_vocab(
        cam_id="cam",
        keyframe_interval=1,
        adaptive_keyframe_stride=False,
        embedding_dim=4,
        enable_cmc=False,
        enable_reid_recovery=False,
        min_crop_blur_var=0.0,
        motion_gate=MotionGateConfig(enabled=False),
        vocab_competition={"enabled": enabled},
        tracker=PipelineConfig.for_open_vocab("cam").tracker.model_copy(
            update={"conf_low": 0.1, "activation_thres": 0.1, "high_conf": 0.1}
        ),
    )


def _run(tmp_path: Path, grounder: Any, enabled: bool, frames: int = 12, lag: int = 0) -> list[int]:
    index = SemanticVideoIndex(tmp_path / "idx.sqlite3", embedding_dim=4)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    emitted: list[int] = []
    now = 0
    config = _config(enabled).model_copy(update={"async_grounding": lag > 0})
    try:
        with (
            mock.patch.object(
                hot_path,
                "AsyncKeyframeGrounder",
                lambda inner, **_kw: FixedLagGrounder(inner, lag=max(lag, 1), clock=lambda: now),
            ),
            HotPathPipeline(
                config,
                grounder=grounder,
                encoder=_Encoder(),
                index=index,
                publish_jpeg=False,
            ) as pipeline,
        ):
            for now in range(frames):
                result = pipeline.process_frame(
                    VideoFrame(frame_idx=now, ts_ms=now * 40, frame_bgr=frame, cam_id="cam"),
                    ["a dog"],
                    score_threshold=0.1,
                )
                emitted.extend(int(t.track_id) for t in result.tracks)
    finally:
        index.close()
    return emitted


@pytest.mark.parametrize("lag", [0, 2], ids=["sync", "async"])
def test_a_box_a_distractor_explains_better_never_becomes_a_track(tmp_path: Path, lag: int) -> None:
    losing = _Grounder([_det(0.2, -1.0)])
    winning = _Grounder([_det(0.2, 1.0)])
    assert _run(tmp_path / "a", losing, enabled=True, lag=lag) == []
    assert _run(tmp_path / "b", winning, enabled=True, lag=lag) != []
    # With the switch off the same detections are used as before.
    assert _run(tmp_path / "c", _Grounder([_det(0.2, -1.0)]), enabled=False, lag=lag) != []


def test_kept_tracks_carry_the_raw_class_score(tmp_path: Path) -> None:
    index = SemanticVideoIndex(tmp_path / "idx.sqlite3", embedding_dim=4)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    scores: list[float] = []
    try:
        with HotPathPipeline(
            _config(True),
            grounder=_Grounder([_det(0.2, 1.0)]),
            encoder=_Encoder(),
            index=index,
            publish_jpeg=False,
        ) as pipeline:
            for now in range(10):
                result = pipeline.process_frame(
                    VideoFrame(frame_idx=now, ts_ms=now * 40, frame_bgr=frame, cam_id="cam"),
                    ["a dog"],
                    score_threshold=0.1,
                )
                scores.extend(float(t.conf) for t in result.tracks if t.time_since_update == 0)
    finally:
        index.close()
    assert scores
    assert all(abs(s - 0.2) < 1e-6 for s in scores)


@pytest.mark.parametrize("enabled", [False, True])
def test_pipeline_asks_for_margins_only_when_competition_is_on(
    tmp_path: Path, enabled: bool
) -> None:
    grounder = _Grounder([])
    _run(tmp_path, grounder, enabled=enabled, frames=1)
    assert grounder.enabled == int(enabled)


def test_a_grounder_without_competition_is_left_alone(tmp_path: Path) -> None:
    assert _run(tmp_path / "on", _PlainGrounder(), enabled=True) == _run(
        tmp_path / "off", _PlainGrounder(), enabled=False
    )


def test_the_request_goes_through_the_batching_proxy() -> None:
    inner = _Grounder([])
    BatchedGrounderProxy(inner).enable_vocab_competition()
    assert inner.enabled == 1
    BatchedGrounderProxy(_PlainGrounder()).enable_vocab_competition()


def test_the_open_vocab_profiles_pass_the_competition_settings_through() -> None:
    config = PipelineConfig.for_open_vocab(
        "cam", vocab_competition={"enabled": True, "margin": 0.5}
    )
    assert config.vocab_competition == VocabCompetitionConfig(enabled=True, margin=0.5)


# --- the adapter ----------------------------------------------------------------------------


def _adapter() -> Any:
    return Owlv2Adapter(device="cpu")


def test_the_adapter_reports_no_margin_until_competition_is_enabled() -> None:
    adapter = _adapter()
    assert adapter._competition is False
    adapter.enable_vocab_competition()
    assert adapter._competition is True


def test_a_bad_pool_or_similarity_fails_at_construction() -> None:
    with pytest.raises(ValueError):
        Owlv2Adapter(device="cpu", competition_pool="nope")
    with pytest.raises(ValueError):
        Owlv2Adapter(device="cpu", competition_similarity=0.0)


def test_margin_is_written_onto_the_detection_of_the_same_box() -> None:
    adapter = _adapter()
    out: list[OpenVocabDetection] = []
    adapter._append_detections(
        np.array([BOX, (300.0, 60.0, 400.0, 200.0)]),
        np.array([0.4, 0.2]),
        [0, 0],
        None,
        np.array([1.5, -0.5]),
        chunk=["a dog"],
        chunk_start=0,
        score_threshold=0.1,
        frame_wh=(640, 480),
        out_detections=out,
    )
    assert [d.margin for d in out] == [1.5, -0.5]


def test_fast_path_rows_carry_their_margin_and_ask_for_the_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ov_analytics.adapters import owlv2

    adapter: Any = Owlv2Adapter(
        device="cuda:0", vision_runner=SimpleNamespace(_engine=object()), fast_path=True
    )
    adapter.enable_vocab_competition()
    adapter._processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 960, "width": 960})
    )
    adapter._model = SimpleNamespace(objectness_predictor=None)
    calls: list[dict[str, Any]] = []

    class _Torch:
        float32 = "float32"
        cuda = SimpleNamespace(is_available=lambda: True)

        @staticmethod
        def tensor(*_a: Any, **_kw: Any) -> Any:
            return object()

        @staticmethod
        def cat(parts: Any, dim: int) -> Any:
            return ("joint", len(parts))

    class _Executor:
        def run(self, *args: Any, **kwargs: Any) -> FastGroundingOutput:
            calls.append({"args": args, **kwargs})
            return FastGroundingOutput(
                scores=np.array([0.5, 0.2]),
                prompt_indices=np.array([0, 0]),
                boxes_xyxy=np.array([[1.0, 2.0, 30.0, 40.0], [5.0, 5.0, 50.0, 60.0]]),
                objectness=None,
                margin=np.array([2.0, -1.0]),
            )

    monkeypatch.setattr(adapter, "_get_cached_text_features", lambda _chunk: (object(), object()))
    monkeypatch.setattr(adapter, "_distractor_inputs", lambda *_a: (object(), object()))
    monkeypatch.setattr(owlv2, "_preprocess_owlv2_bgr_to_cuda_tensor", lambda *_a, **_kw: object())
    adapter._fast_executor = _Executor()
    detections = adapter._infer_one_fast_locked(
        np.zeros((48, 64, 3), dtype=np.uint8),
        ["a dog"],
        score_threshold=0.1,
        torch_mod=_Torch,
    )
    assert [d.margin for d in detections] == [2.0, -1.0]
    assert calls[0]["n_prompts"] == 1


def test_a_grounder_that_reports_margins_by_itself_is_not_filtered_twice() -> None:
    """The filter reads the margin and nothing else, so reported values pass through."""
    det = _det(0.12, 0.7)
    assert apply_vocab_competition([det], ON) == [det]


# --- profiles and call sites ---------------------------------------------------------------


def test_search_profile_has_competition_on_top_of_the_default() -> None:
    search = PipelineConfig.for_open_vocab_search("cam")
    assert search.vocab_competition == PipelineConfig.for_open_vocab("cam").vocab_competition
    assert search.vocab_competition.enabled is True
    assert search.objectness_recovery.enabled is True


def test_the_opt_out_is_a_one_liner_and_changes_nothing_else() -> None:
    off = PipelineConfig.for_open_vocab("cam", vocab_competition=VocabCompetitionConfig())
    assert off.vocab_competition.enabled is False
    assert off.objectness_recovery.enabled is True


def test_folder_ingest_of_a_detector_without_margins_turns_competition_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops import folder_demo

    from .test_omdet_optional import _Omdet

    monkeypatch.setattr(folder_demo, "omdet_unavailable_reason", lambda: None)
    monkeypatch.setattr(folder_demo, "OmDetTurboGrounder", lambda: _Omdet(None))
    _grounder, make_config, name = folder_demo.choose_grounder("omdet-turbo", log=lambda _m: None)
    config = make_config(cam_id="a", embedding_dim=8)
    assert name == "omdet-turbo"
    assert config.vocab_competition.enabled is False
    assert config.objectness_recovery.enabled is False


def test_the_index_manifest_version_moved_with_the_search_profile() -> None:
    from ops import folder_demo

    assert folder_demo._MANIFEST_VERSION == 3


def test_memo_rows_omit_a_margin_that_is_none_and_keep_one_that_is_set() -> None:
    from eval.davis_quality_common import memo_row

    without = memo_row(_det(0.5, None))
    assert "margin" not in without
    assert set(without) == {"xyxy", "conf", "label", "prompt_index", "objectness"}
    assert memo_row(_det(0.5, -0.25))["margin"] == -0.25
    assert OpenVocabDetection(**without) == _det(0.5, None)


def test_the_memo_stores_no_margin_key_for_detections_without_one(tmp_path: Path) -> None:
    import json

    from eval.davis_quality_common import CachedGrounder

    class _Adapter:
        def __init__(self, **_kw: Any) -> None:
            return None

        def ground(
            self, frame: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            return [_det(0.4, None), _det(0.2, 1.5)]

        def unload(self) -> None:
            return None

    cached = CachedGrounder(
        kwargs={}, device="cpu", cache_path=tmp_path / "m.sqlite3", factory=_Adapter
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    try:
        first = cached.ground(frame, ["a dog"])
        stored = [bytes(v) for (v,) in cached._store._con.execute("SELECT value FROM kv")]
        rows = json.loads(stored[0])
        assert "margin" not in rows[0] and rows[1]["margin"] == 1.5
        assert cached.ground(frame, ["a dog"]) == first and cached.hits == 1
    finally:
        cached.close()
