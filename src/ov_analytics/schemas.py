"""Strict Pydantic v2 boundary contracts rejecting bool coercion and NaN/Inf."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.runtime.vram_governor import VramBudgetConfig
from cv_edge_sdk.tracking.cmc import CMCConfig
from cv_edge_sdk.tracking.kalman_nsa import KalmanConfig
from cv_edge_sdk.tracking.tracker import UnifiedTrackerConfig
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


def _reject_bool_int(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected strict integer (not bool), got {type(val).__name__}")
    return val


def _reject_bool_float(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected finite float (not bool), got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float, got {fval!r}")
    return fval


def _validate_xyxy(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError(f"xyxy must have 4 elements, got {len(box)}")
    x1, y1, x2, y2 = (_reject_bool_float(v) for v in box)
    if x1 < 0.0 or y1 < 0.0 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid xyxy box {(x1, y1, x2, y2)}: require 0 <= x1 < x2, 0 <= y1 < y2")
    return (x1, y1, x2, y2)


def _strip_non_empty(val: str) -> str:
    cleaned = val.strip()
    if not cleaned:
        raise ValueError("String field must not be blank")
    return cleaned


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TextPromptSpec(_StrictModel):
    """Natural-language prompt specification."""

    kind: Literal["text"] = "text"
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt text must not be blank")
        return cleaned


class BoxPromptSpec(_StrictModel):
    """Bounding-box prompt specification."""

    kind: Literal["box"] = "box"
    xyxy: tuple[float, float, float, float]
    label: str | None = None

    @field_validator("xyxy", mode="before")
    @classmethod
    def _check_box(cls, value: Any) -> tuple[float, float, float, float]:
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError("xyxy must be a 4-element sequence")
        return _validate_xyxy((value[0], value[1], value[2], value[3]))


class PointPromptSpec(_StrictModel):
    """Point prompt specification."""

    kind: Literal["point"] = "point"
    xy: tuple[float, float]
    is_positive: StrictBool = True

    @field_validator("xy", mode="before")
    @classmethod
    def _check_xy(cls, value: Any) -> tuple[float, float]:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("xy must be a 2-element sequence")
        x = _reject_bool_float(value[0])
        y = _reject_bool_float(value[1])
        if x < 0.0 or y < 0.0:
            raise ValueError(f"Point coordinates must be >= 0, got {(x, y)}")
        return (x, y)


PromptSpec = Annotated[
    TextPromptSpec | BoxPromptSpec | PointPromptSpec,
    Field(discriminator="kind"),
]


class OpenVocabDetection(_StrictModel):
    """Single detection emitted by an open-vocabulary grounder."""

    xyxy: tuple[float, float, float, float]
    conf: float = Field(ge=0.0, le=1.0)
    label: str = Field(min_length=1)
    prompt_index: int = Field(ge=0)
    # Class-agnostic probability that the box contains an object, if the detector predicts one.
    objectness: float | None = Field(default=None, ge=0.0, le=1.0)
    # The detector's own score before any monotone map onto the reported scale of `conf`, for
    # detectors that apply one (OmDet-Turbo). None when `conf` is the detector's own score.
    raw_conf: float | None = Field(default=None, ge=0.0, le=1.0)
    # Logit of the prompt minus the best logit among the distractor names it competed with in the
    # same class head (`ov_analytics.adapters.vocab_competition`), if the detector computed one.
    margin: float | None = Field(default=None, ge=-1e4, le=1e4)

    @field_validator("label")
    @classmethod
    def _check_label(cls, value: str) -> str:
        return _strip_non_empty(value)

    @field_validator("xyxy", mode="before")
    @classmethod
    def _check_box(cls, value: Any) -> tuple[float, float, float, float]:
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError("xyxy must be a 4-element sequence")
        return _validate_xyxy((value[0], value[1], value[2], value[3]))

    @field_validator("conf", mode="before")
    @classmethod
    def _check_conf(cls, value: Any) -> float:
        return _reject_bool_float(value)

    @field_validator("prompt_index", mode="before")
    @classmethod
    def _check_prompt_index(cls, value: Any) -> int:
        return _reject_bool_int(value)


class MaskRLE(_StrictModel):
    """COCO-compatible Fortran-order binary mask RLE."""

    size_hw: tuple[int, int]
    counts: tuple[int, ...]

    @field_validator("size_hw", mode="before")
    @classmethod
    def _check_size_hw(cls, value: Any) -> tuple[int, int]:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("size_hw must be a 2-element (H, W) sequence")
        h = _reject_bool_int(value[0])
        w = _reject_bool_int(value[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"size_hw must be positive, got {(h, w)}")
        return (h, w)

    @field_validator("counts", mode="before")
    @classmethod
    def _check_counts(cls, value: Any) -> tuple[int, ...]:
        if not isinstance(value, (tuple, list)) or len(value) == 0:
            raise ValueError("counts must be a non-empty sequence of non-negative integers")
        out: list[int] = []
        for item in value:
            c = _reject_bool_int(item)
            if c < 0:
                raise ValueError(f"RLE count must be >= 0, got {c}")
            out.append(c)
        return tuple(out)

    @model_validator(mode="after")
    def _check_total_pixels(self) -> MaskRLE:
        expected = self.size_hw[0] * self.size_hw[1]
        actual = sum(self.counts)
        if actual != expected:
            raise ValueError(f"sum(counts)={actual} does not match H*W={expected}")
        return self


class TrackMaskRecord(_StrictModel):
    """Masklet observation linked to a tracked object."""

    track_id: int
    frame_idx: int = Field(ge=0)
    ts_ms: int = Field(ge=0)
    class_label: str = Field(min_length=1)
    bbox_xyxy: tuple[float, float, float, float] | None = None
    mask_rle: MaskRLE
    j_score: float | None = Field(default=None, ge=0.0, le=1.0)
    f_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("class_label")
    @classmethod
    def _check_class_label(cls, value: str) -> str:
        return _strip_non_empty(value)

    @field_validator("track_id", "frame_idx", "ts_ms", mode="before")
    @classmethod
    def _check_ints(cls, value: Any) -> int:
        return _reject_bool_int(value)

    @field_validator("bbox_xyxy", mode="before")
    @classmethod
    def _check_bbox(cls, value: Any) -> tuple[float, float, float, float] | None:
        if value is None:
            return None
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError("bbox_xyxy must be a 4-element sequence")
        return _validate_xyxy((value[0], value[1], value[2], value[3]))

    @field_validator("j_score", "f_score", mode="before")
    @classmethod
    def _check_scores(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _reject_bool_float(value)


class SemanticIndexRecord(_StrictModel):
    """Metadata record describing an indexed semantic tracklet observation."""

    uid: str = Field(min_length=1)
    track_id: int
    cam_id: str = Field(min_length=1)
    class_label: str = Field(min_length=1)
    t_start_ms: int = Field(ge=0)
    t_end_ms: int = Field(ge=0)
    embedding_dim: int = Field(default=768, gt=0)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("uid", "cam_id", "class_label")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        return _strip_non_empty(value)

    @field_validator("track_id", "t_start_ms", "t_end_ms", "embedding_dim", mode="before")
    @classmethod
    def _check_ints(cls, value: Any) -> int:
        return _reject_bool_int(value)

    @field_validator("confidence", mode="before")
    @classmethod
    def _check_conf(cls, value: Any) -> float:
        return _reject_bool_float(value)

    @model_validator(mode="after")
    def _check_time_order(self) -> SemanticIndexRecord:
        if self.t_start_ms > self.t_end_ms:
            raise ValueError("t_start_ms must be <= t_end_ms")
        return self


class NaturalLanguageQuery(_StrictModel):
    """Natural-language retrieval query against SemanticVideoIndex."""

    query_text: str = Field(min_length=1)
    cam_id: str | None = None
    min_t_ms: int | None = Field(default=None, ge=0)
    max_t_ms: int | None = Field(default=None, ge=0)
    top_k: int = Field(default=10, ge=1, le=200)
    min_calibrated_score: float = Field(default=0.0, ge=0.0, le=1.0)
    deduplicate_tracks: StrictBool = False

    @field_validator("query_text")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query_text must not be blank")
        return cleaned

    @field_validator("cam_id")
    @classmethod
    def _check_opt_cam_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_non_empty(value)

    @field_validator("min_t_ms", "max_t_ms", mode="before")
    @classmethod
    def _check_opt_int(cls, value: Any) -> int | None:
        if value is None:
            return None
        return _reject_bool_int(value)

    @field_validator("top_k", mode="before")
    @classmethod
    def _check_top_k(cls, value: Any) -> int:
        return _reject_bool_int(value)

    @field_validator("min_calibrated_score", mode="before")
    @classmethod
    def _check_score(cls, value: Any) -> float:
        return _reject_bool_float(value)

    @model_validator(mode="after")
    def _check_window(self) -> NaturalLanguageQuery:
        if (
            self.min_t_ms is not None
            and self.max_t_ms is not None
            and self.min_t_ms > self.max_t_ms
        ):
            raise ValueError(f"min_t_ms ({self.min_t_ms}) must be <= max_t_ms ({self.max_t_ms})")
        return self


class QueryMatch(_StrictModel):
    """Single natural-language retrieval hit."""

    uid: str = Field(min_length=1)
    track_id: int
    # Writing session (one SemanticVideoIndex instance) that produced the track. Identify a
    # track by (run_id, cam_id, track_id); treat `uid` as opaque.
    run_id: int = Field(default=0, ge=0)
    cam_id: str = Field(min_length=1)
    class_label: str = Field(min_length=1)
    t_start_ms: int = Field(ge=0)
    t_end_ms: int = Field(ge=0)
    raw_cosine: float
    calibrated_score: float = Field(ge=0.0, le=1.0)
    # `t_start_ms`/`t_end_ms` above are the timestamp of the scored observation. These locate it
    # in its frame and give the first and last indexed sighting of its track.
    frame_idx: int | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None
    track_t_start_ms: int | None = None
    track_t_end_ms: int | None = None
    # Detector class score of the scored observation, and whether that detection was only used
    # because of objectness recovery.
    conf: float | None = None
    recovered: StrictBool = False

    @field_validator("track_id", "run_id", "t_start_ms", "t_end_ms", mode="before")
    @classmethod
    def _check_ints(cls, value: Any) -> int:
        return _reject_bool_int(value)

    @field_validator("raw_cosine", "calibrated_score", mode="before")
    @classmethod
    def _check_floats(cls, value: Any) -> float:
        return _reject_bool_float(value)


class VlmVerificationOutput(_StrictModel):
    """Structured output contract returned by async VLM verification."""

    event_id: str = Field(min_length=1)
    verified: StrictBool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)
    detected_attributes: tuple[str, ...] = ()

    @field_validator("event_id", "reasoning")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        return _strip_non_empty(value)

    @field_validator("confidence", mode="before")
    @classmethod
    def _check_conf(cls, value: Any) -> float:
        return _reject_bool_float(value)


def open_vocab_tracker_preset(**overrides: Any) -> UnifiedTrackerConfig:
    """Return a UnifiedTrackerConfig tuned for noisy keyframe open-vocab detection."""
    defaults: dict[str, Any] = {
        "high_conf": 0.28,
        "conf_low": 0.18,
        "activation_thres": 0.30,
        "min_consecutive_frames": 2,
        "instant_confirm_conf": 0.48,
        "fast_confirm_conf": 0.38,
        "tentative_max_miss": 2,
        "allocate_id_on_confirm": True,
        "stage_order_mode": "p2_per_class_deferred",
        "beta_1": 0.25,
        "b_base": 0.40,
        "min_biou_s1": 0.18,
        "min_biou_s2": 0.12,
        "min_biou_s3": 0.08,
        "stage3_max_tsu": 15,
        "lost_track_buffer_frames": 25,
        "cross_class_matching": True,
        "cross_class_min_biou": 0.40,
        "size_ratio_max": 2.5,
        "enable_class_voting": True,
        "class_vote_decay": 0.85,
        "enable_oru": False,
        "ocm_weight": 0.15,
        "cmc_after_predict": True,
        "dedup_before_spawn": True,
        "dedup_active_only": True,
        "dedup_rank_mode": "hits_age_conf",
        "spawn_nested_guard": True,
        "spawn_overlap_iou_max": 0.45,
        "dup_track_iou_thres": 0.50,
        "dup_track_nested_iou": 0.40,
        "dup_track_nested_iomin": 0.85,
        "clip_to_frame": True,
        "clip_predicted_boxes": True,
        "emit_coasting_on_predict_only": True,
        "kalman": KalmanConfig(
            nsa_mode="inv_conf_var",
            nsa_alpha_min=0.15,
            nsa_alpha_max=4.0,
            damp_pos_velocity=False,
            coasting_velocity_damping=0.5,
            min_box_size=1.0,
            init_pos_uses_qp=True,
        ),
    }
    defaults.update(overrides)
    return UnifiedTrackerConfig(**defaults)


class ObjectnessRecoveryConfig(_StrictModel):
    """Which low-score detections may reach the tracker, see `pipeline/objectness_recovery.py`."""

    enabled: StrictBool = False
    # Boxes under this class score are never used.
    score_floor: float = Field(default=0.10, ge=0.0, le=1.0)
    # Objectness a box under `tracker.conf_low` needs to extend an existing track.
    sustain_objectness: float = Field(default=0.20, ge=0.0, le=1.0)
    # Objectness a box needs to start a tentative track, absolute and as a fraction of the highest
    # objectness among the frame's admissible boxes.
    spawn_objectness: float = Field(default=0.20, ge=0.0, le=1.0)
    spawn_relative_objectness: float = Field(default=0.97, ge=0.0, le=1.0)


class VocabCompetitionConfig(_StrictModel):
    """Which low-score detections lose to a distractor name, see `pipeline/vocab_competition.py`.

    The detector scores every box against the prompts and a pool of other names. A detection whose
    class score is under `scope` is dropped unless its prompt beats every distractor by `margin`
    logits. A detector that reports no margin (everything but OWLv2) is not affected.
    """

    enabled: StrictBool = False
    margin: float = Field(default=0.0, ge=-100.0, le=100.0)
    # Detections at or above this class score are never dropped (the tracker spawn threshold).
    scope: float = Field(default=0.30, ge=0.0, le=1.0)


class PipelineConfig(_StrictModel):
    """Top-level configuration for HotPathPipeline and cascade policies."""

    cam_id: str = Field(min_length=1)
    keyframe_interval: int = Field(default=5, ge=1)
    embedding_dim: int = Field(default=768, ge=1)
    siglip_logit_scale: float = Field(default=10.0, gt=0.0)
    siglip_logit_bias: float = -2.0
    allow_non_commercial_teacher: StrictBool = False
    privacy_mode: Literal["strict", "relaxed"] = "strict"
    enable_cmc: StrictBool = True
    adaptive_keyframe_stride: StrictBool = True
    adaptive_min_stride: int = Field(default=2, ge=1)
    enable_reid_recovery: StrictBool = True
    reid_cos_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    reid_max_gap_frames: int = Field(default=30, ge=1)
    reid_max_center_dist_ratio: float = Field(default=0.40, gt=0.0)
    reid_ema_alpha: float = Field(default=0.30, gt=0.0, le=1.0)
    reindex_cooldown_frames: int = Field(default=0, ge=0)
    min_crop_size_px: int = Field(default=1, ge=1)
    min_crop_blur_var: float = Field(default=0.0, ge=0.0)
    crop_context_margin: float = Field(default=0.0, ge=0.0, le=0.5)
    max_crops_per_keyframe: int = Field(default=0, ge=0)
    async_grounding: StrictBool = False
    async_embedding: StrictBool = False
    cmc_max_width: int = Field(default=480, ge=0)
    max_async_lag_frames: int = Field(default=24, ge=1)
    # Disable cross-class matching in the tracker. With it on, the spawn guard and duplicate
    # suppression treat overlapping boxes of any two labels as one object (rider and horse).
    class_aware_tracks: StrictBool = False
    # Move late async detections by the optical flow inside each box, not only by camera motion.
    async_object_motion: StrictBool = False
    # Let low-score detections with high detector objectness start and extend tracks.
    objectness_recovery: ObjectnessRecoveryConfig = Field(default_factory=ObjectnessRecoveryConfig)
    # Drop low-score detections that a distractor name explains better than the prompt.
    vocab_competition: VocabCompetitionConfig = Field(default_factory=VocabCompetitionConfig)
    # Persist a small JPEG of every embedded crop with its observation, for result thumbnails.
    # Off by default: it puts pixels from the video into the index database.
    store_thumbnails: StrictBool = False

    @field_validator("cam_id")
    @classmethod
    def _check_cam_id(cls, value: str) -> str:
        return _strip_non_empty(value)

    motion_gate: MotionGateConfig = Field(default_factory=MotionGateConfig)
    cmc: CMCConfig = Field(default_factory=CMCConfig)
    tracker: UnifiedTrackerConfig = Field(default_factory=UnifiedTrackerConfig)
    vram_budget: VramBudgetConfig = Field(default_factory=VramBudgetConfig)

    @field_validator(
        "keyframe_interval",
        "embedding_dim",
        "adaptive_min_stride",
        "reid_max_gap_frames",
        "reindex_cooldown_frames",
        "min_crop_size_px",
        "max_crops_per_keyframe",
        "cmc_max_width",
        "max_async_lag_frames",
        mode="before",
    )
    @classmethod
    def _check_ints(cls, value: Any) -> int:
        return _reject_bool_int(value)

    @field_validator(
        "siglip_logit_scale",
        "siglip_logit_bias",
        "reid_cos_threshold",
        "reid_max_center_dist_ratio",
        "reid_ema_alpha",
        "min_crop_blur_var",
        "crop_context_margin",
        mode="before",
    )
    @classmethod
    def _check_floats(cls, value: Any) -> float:
        return _reject_bool_float(value)

    @classmethod
    def for_open_vocab(cls, cam_id: str, **overrides: Any) -> PipelineConfig:
        """Build a PipelineConfig with open-vocab tracker, CMC, adaptive stride, and Re-ID.

        With OWLv2 this admits low-score objects by objectness (`objectness_recovery`) and keeps a
        low-score box only if its prompt beats a pool of distractor names (`vocab_competition`),
        with three-hit confirmation. On the DAVIS dev videos that is recall `0.291 -> 0.380`;
        precision is not distinguishable from unchanged (`+0.033`, 95% CI `-0.043` to `+0.100`)
        and so are false tracks for prompts of absent classes (`3 -> 3` over 50 videos). That was
        measured with prompts that are LVIS names. STATUS.md section 2.17 measured other prompts on
        the same dev videos: with hypernyms (`a person`, `an animal`, `a vehicle`) recall rises
        `0.029 -> 0.219` but false boxes per frame rise `0.027 -> 0.221` (+0.194, 95% CI +0.088 to
        +0.325), and with `a motorcycle`, `a dog`, `a person` they rise `0.182 -> 0.323`; with
        colour-attribute phrases recall is `0.018` lower (CI -0.057 to +0.012, not distinguishable)
        and false boxes fall; with 64 labels recall rises `0.293 -> 0.371` and ID switches per 1k GT
        rise by `1.12` (CI 0.00 to +2.48); Vietnamese prompts return nothing with either profile;
        four-stream `30 fps` capacity is unchanged (+1 to +1.6 ms per detector call, +38 MiB). The
        effect of each component alone was not measured. To get the previous behaviour use
        `for_open_vocab_classic`, which is also the profile for detectors that report neither
        objectness nor margins (OmDet-Turbo, the CPU edge grounder): for them recovery would only
        lower the grounding threshold and competition has nothing to read.
        """
        defaults: dict[str, Any] = {
            "cam_id": cam_id,
            "keyframe_interval": 5,
            "enable_cmc": True,
            "adaptive_keyframe_stride": True,
            "enable_reid_recovery": True,
            "reindex_cooldown_frames": 15,
            "min_crop_size_px": 20,
            "min_crop_blur_var": 15.0,
            "crop_context_margin": 0.12,
            # Chosen on the DAVIS dev split (docs/benchmarks/quality_tracking_dev_*.json).
            # Only has an effect together with async_grounding=True.
            "async_object_motion": True,
            # Selected together with recovery and competition, STATUS.md section 2.15.
            "tracker": open_vocab_tracker_preset(min_consecutive_frames=3),
            "objectness_recovery": ObjectnessRecoveryConfig(enabled=True),
            "vocab_competition": VocabCompetitionConfig(enabled=True),
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def for_open_vocab_classic(cls, cam_id: str, **overrides: Any) -> PipelineConfig:
        """`for_open_vocab` as it was before objectness recovery and vocabulary competition.

        Two-hit confirmation, no recovery, no competition. The opt-out for OWLv2, and the profile
        for detectors that report no objectness and no margin (OmDet-Turbo, the CPU edge grounder):
        recovery would only lower their grounding threshold and competition has nothing to read.
        """
        defaults: dict[str, Any] = {
            "tracker": open_vocab_tracker_preset(),
            "objectness_recovery": ObjectnessRecoveryConfig(),
            "vocab_competition": VocabCompetitionConfig(),
        }
        defaults.update(overrides)
        return cls.for_open_vocab(cam_id, **defaults)

    @classmethod
    def for_cpu_edge(cls, cam_id: str, **overrides: Any) -> PipelineConfig:
        """`for_open_vocab` for a live stream on a CPU-only box.

        Grounding and embedding run off the frame loop, and every second frame is offered to the
        detector, so a 30 fps stream can get up to 15 detector results per second. Meant to be used
        with `TextConditionedCpuGrounder`; measured in STATUS.md section 2.13.
        """
        defaults: dict[str, Any] = {
            "keyframe_interval": 2,
            "async_grounding": True,
            "async_embedding": True,
            "max_crops_per_keyframe": 4,
            "cmc_max_width": 320,
        }
        defaults.update(overrides)
        return cls.for_open_vocab_classic(cam_id, **defaults)

    @classmethod
    def for_open_vocab_search(cls, cam_id: str, **overrides: Any) -> PipelineConfig:
        """`for_open_vocab` tuned for building a search index: more recall, slower to confirm.

        Keyframe interval 3 and four-hit confirmation on top of objectness recovery and vocabulary
        competition, selected and measured together with OWLv2 (STATUS.md sections 2.11 and 2.15).
        Not for live monitoring or class-based alerts: short tracks take longer to appear, and
        grounding runs on `39%` more frames.
        """
        defaults: dict[str, Any] = {
            "keyframe_interval": 3,
            "objectness_recovery": ObjectnessRecoveryConfig(enabled=True),
            "tracker": open_vocab_tracker_preset(min_consecutive_frames=4),
        }
        defaults.update(overrides)
        return cls.for_open_vocab(cam_id, **defaults)
