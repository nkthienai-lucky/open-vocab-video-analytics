"""Shared plumbing of the DAVIS-2017 retrieval and tracking quality benchmarks.

Both benchmarks run the unmodified `HotPathPipeline` frame by frame. Model outputs (OWLv2
detections, SigLIP 2 embeddings) are memoised on disk, keyed by the exact input pixels or text and
by the source of the adapter that produced them, so repeated runs are deterministic and only a
cache miss loads a model. Asynchronous grounding is replaced by `FixedLagGrounder`, which delivers
results a fixed number of frames late instead of whenever a thread happens to finish.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.tracking.tracker import UnifiedTrackerConfig

from ov_analytics.adapters.grounding_dino import OmDetTurboGrounder
from ov_analytics.adapters.omdet_trt import DEFAULT_OMDET_TRT_ENGINE, OmdetTurboTrtGrounder
from ov_analytics.adapters.owlv2 import (
    DEFAULT_OWLV2_MODEL,
    Owlv2Adapter,
    filter_and_nms_detections,
    open_owlv2_vision_runner,
)
from ov_analytics.adapters.siglip2 import DEFAULT_SIGLIP2_MODEL, Siglip2Encoder
from ov_analytics.eval_metrics.moment_retrieval import Box, gt_boxes_by_object_id
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import hot_path
from ov_analytics.pipeline.async_grounder import AsyncGroundResult
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DAVIS_ROOT = REPO_ROOT / "data" / "raw" / "davis2017" / "DAVIS"
CACHE_DIR = REPO_ROOT / "data" / "cache" / "davis_quality"
MODELS_DIR = REPO_ROOT / "data" / "models"
SPLIT_PATH = REPO_ROOT / "eval" / "davis_quality" / "split.json"
PROFILES = {
    "default": PipelineConfig.for_open_vocab,
    "classic": PipelineConfig.for_open_vocab_classic,
    "search": PipelineConfig.for_open_vocab_search,
}
QUERIES_PATH = REPO_ROOT / "eval" / "davis_quality" / "retrieval_queries.json"
DAVIS_FPS = 24.0


def load_split(path: Path = SPLIT_PATH) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {"dev": list(raw["dev"]), "test": list(raw["test"])}


def parse_shard(spec: str | None) -> tuple[int, int] | None:
    """`"I/N"` -> `(I, N)`: this process takes sequences I, I+N, ... of the sorted split."""
    if spec is None:
        return None
    index, _, count = spec.partition("/")
    i, n = int(index), int(count)
    if not 0 <= i < n:
        raise ValueError(f"shard must be I/N with 0 <= I < N, got {spec!r}")
    return i, n


def load_queries() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    return loaded


@dataclass(frozen=True)
class DavisSequence:
    name: str
    frame_paths: tuple[Path, ...]
    mask_paths: tuple[Path, ...]

    def read_frame(self, idx: int) -> np.ndarray:
        frame = cv2.imread(str(self.frame_paths[idx]))
        if frame is None:
            raise FileNotFoundError(f"Cannot read DAVIS frame {self.frame_paths[idx]}")
        return np.asarray(frame)

    @cached_property
    def gt(self) -> tuple[dict[int, Box], ...]:
        out: list[dict[int, Box]] = []
        for path in self.mask_paths:
            mask = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if mask is None:
                raise FileNotFoundError(f"Cannot read DAVIS annotation {path}")
            out.append(gt_boxes_by_object_id(np.asarray(mask)))
        return tuple(out)


def load_sequence(name: str, root: Path = DAVIS_ROOT) -> DavisSequence:
    frames = tuple(sorted((root / "JPEGImages" / "480p" / name).glob("*.jpg")))
    if not frames:
        raise FileNotFoundError(f"No DAVIS frames for sequence '{name}' under {root}")
    masks = tuple(root / "Annotations" / "480p" / name / f"{p.stem}.png" for p in frames)
    return DavisSequence(name=name, frame_paths=frames, mask_paths=masks)


class UnionGrounder:
    """OWLv2 and OmDet-Turbo run on every call; their boxes are merged by the shared NMS.

    The higher score wins a duplicate, so a box that survives from OWLv2 keeps its objectness and
    one from OmDet-Turbo has none. Both models are resident, which is what the arm costs.
    """

    def __init__(self, *, device: str, **owlv2_kwargs: Any) -> None:
        self._owl = Owlv2Adapter(device=device, **owlv2_kwargs)
        self._omdet = OmDetTurboGrounder(device=device)
        self.estimated_vram_mb = self._owl.estimated_vram_mb + self._omdet.estimated_vram_mb

    def enable_objectness(self) -> None:
        self._owl.enable_objectness()

    def load(self) -> None:
        self._owl.load()
        self._omdet.load()

    def unload(self) -> None:
        self._owl.unload()
        self._omdet.unload()

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        merged = [
            *self._owl.ground(frame_bgr, prompts, score_threshold=score_threshold),
            *self._omdet.ground(frame_bgr, prompts, score_threshold=score_threshold),
        ]
        h, w = frame_bgr.shape[:2]
        return filter_and_nms_detections(merged, (w, h))


def owlv2_grounder(
    *, device: str, engine: str | None = None, detector: str | None = None, **kwargs: Any
) -> Any:
    """`Owlv2Adapter` in PyTorch, or on a TensorRT engine from `data/models/` if one is named.

    `detector="omdet-turbo"` selects the opt-in OmDet-Turbo grounder (PyTorch) instead and
    `detector="omdet-turbo-trt"` the same model on a TensorRT engine (`engine` names a file in
    `data/models/`, default `omdet_turbo_dyn_fp16.engine`); a missing engine is an error here, never
    a silent fall back to another detector.
    """
    if detector == "union":
        return UnionGrounder(device=device, **kwargs)
    if detector == "omdet-turbo-trt":
        if kwargs:
            raise ValueError("omdet-turbo-trt takes no OWLv2 options")
        return OmdetTurboTrtGrounder(
            device=device, engine_path=None if engine is None else MODELS_DIR / engine
        )
    if detector == "omdet-turbo":
        if engine is not None or kwargs:
            raise ValueError("omdet-turbo takes no engine or OWLv2 options")
        return OmDetTurboGrounder(device=device)
    if detector is not None:
        raise ValueError(f"unknown detector {detector!r}")
    if engine is None:
        return Owlv2Adapter(device=device, **kwargs)
    runner = open_owlv2_vision_runner(MODELS_DIR / engine)
    return Owlv2Adapter(device=device, vision_runner=runner, **kwargs)


def owlv2_module_at(revision: str) -> Any:
    """`adapters/owlv2.py` as committed at `revision`, imported next to the checked-out one.

    For comparing outputs or latency against an older adapter in the same environment. The module
    resolves its own `ov_analytics` imports to the checkout.
    """
    source = _git(REPO_ROOT, "show", f"{revision}:src/ov_analytics/adapters/owlv2.py")
    name = f"owlv2_at_{revision}"
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, f"{revision}:owlv2.py", "exec"), module.__dict__)
    return module


def _module_origin(module: str) -> str:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ImportError(f"Cannot locate source of {module}")
    return spec.origin


def _source_digest(module: str) -> str:
    return hashlib.sha256(Path(_module_origin(module)).read_bytes()).hexdigest()


class _KeyValueStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Several benchmark processes may share one memo; wait for the writer instead of failing.
        self._con = sqlite3.connect(path, timeout=120.0)
        # A memo can be recomputed, so durability is not worth an fsync per row.
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=OFF")
        self._con.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value BLOB)")

    def get(self, key: str) -> bytes | None:
        row = self._con.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return None if row is None else bytes(row[0])

    def put(self, key: str, value: bytes) -> None:
        with self._con:
            self._con.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, value))

    def close(self) -> None:
        self._con.close()


def _digest(*parts: bytes | str) -> str:
    h = hashlib.sha256()
    for part in parts:
        raw = part.encode() if isinstance(part, str) else part
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _array_digest(arr: np.ndarray) -> str:
    return _digest(str(arr.shape), str(arr.dtype), np.ascontiguousarray(arr).tobytes())


# Optional detection fields that are left out of a memo row while they are None, so that a memo
# written by this checkout still loads in a checkout whose `OpenVocabDetection` forbids the key.
_OPTIONAL_MEMO_KEYS = ("margin", "raw_conf")


def memo_row(detection: OpenVocabDetection) -> dict[str, Any]:
    """A detection as stored in the memo: optional keys that are None are omitted."""
    row = detection.model_dump()
    for key in _OPTIONAL_MEMO_KEYS:
        if row.get(key) is None:
            row.pop(key, None)
    return row


class CachedGrounder:
    """OWLv2 behind an on-disk memo. The model is only loaded on the first cache miss."""

    estimated_vram_mb = 0

    def __init__(
        self,
        *,
        kwargs: Mapping[str, Any],
        device: str,
        cache_path: Path,
        factory: Callable[..., Any] = owlv2_grounder,
    ) -> None:
        self._kwargs = dict(kwargs)
        self._device = device
        self._factory = factory
        self._adapter: Any = None
        self._store = _KeyValueStore(cache_path)
        self._fingerprint = self._make_fingerprint()
        self.hits = 0
        self.misses = 0

    def _make_fingerprint(self) -> str:
        parts = [
            _source_digest("ov_analytics.adapters.owlv2"),
            _source_digest("ov_analytics.adapters.vocab_competition"),
            _file_digest(
                Path(_module_origin("ov_analytics.adapters.vocab_competition")).with_name(
                    "distractor_vocabulary.json"
                )
            ),
            DEFAULT_OWLV2_MODEL,
            self._device.split(":")[0],
            json.dumps(self._kwargs, sort_keys=True),
        ]
        if self._kwargs.get("detector") is not None:
            parts.append(_source_digest("ov_analytics.adapters.grounding_dino"))
        engine = self._kwargs.get("engine")
        if self._kwargs.get("detector") == "omdet-turbo-trt":
            parts.append(_source_digest("ov_analytics.adapters.omdet_trt"))
            parts.append(
                _file_digest(DEFAULT_OMDET_TRT_ENGINE if engine is None else MODELS_DIR / engine)
            )
        elif engine is not None:
            parts.append(_source_digest("ov_analytics.adapters.owlv2_fast"))
            parts.append(_file_digest(MODELS_DIR / str(engine)))
        return _digest(*parts)

    def enable_objectness(self) -> None:
        """Detections with objectness are different cache entries from detections without."""
        if self._kwargs.get("compute_objectness"):
            return
        self._kwargs["compute_objectness"] = True
        self._fingerprint = self._make_fingerprint()
        if self._adapter is not None:
            self._adapter.enable_objectness()

    def enable_vocab_competition(self) -> None:
        """Detections with margins are different cache entries from detections without."""
        if self._kwargs.get("_competition"):
            return
        self._kwargs["_competition"] = True
        self._fingerprint = self._make_fingerprint()
        if self._adapter is not None:
            self._adapter.enable_vocab_competition()

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        key = _digest(
            self._fingerprint,
            _array_digest(frame_bgr),
            json.dumps(list(prompts)),
            repr(float(score_threshold)),
        )
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return [OpenVocabDetection(**row) for row in json.loads(cached)]
        self.misses += 1
        if self._adapter is None:
            public = {k: v for k, v in self._kwargs.items() if not k.startswith("_")}
            self._adapter = self._factory(device=self._device, **public)
            if self._kwargs.get("_competition"):
                self._adapter.enable_vocab_competition()
        dets: list[OpenVocabDetection] = list(
            self._adapter.ground(frame_bgr, prompts, score_threshold=score_threshold)
        )
        self._store.put(key, json.dumps([memo_row(d) for d in dets]).encode())
        return dets

    def close(self) -> None:
        if self._adapter is not None:
            self._adapter.unload()
        self._store.close()


class CachedEncoder:
    """SigLIP 2 behind an on-disk memo of crop and text embeddings."""

    estimated_vram_mb = 0

    def __init__(
        self,
        *,
        device: str,
        cache_path: Path,
        text_kwargs: Mapping[str, Any] | None = None,
        factory: Callable[..., Any] = Siglip2Encoder,
    ) -> None:
        self._device = device
        self._text_kwargs = dict(text_kwargs or {})
        self._factory = factory
        self._encoder: Any = None
        self._store = _KeyValueStore(cache_path)
        base = _digest(
            _source_digest("ov_analytics.adapters.siglip2"),
            DEFAULT_SIGLIP2_MODEL,
            device.split(":")[0],
        )
        self._crop_fingerprint = _digest(base, "crop")
        self._text_fingerprint = _digest(
            base, "text", json.dumps(self._text_kwargs, sort_keys=True)
        )
        meta_key = _digest(base, "meta")
        cached = self._store.get(meta_key)
        if cached is None:
            enc = self._load()
            enc.load()
            meta = {
                "model_id": enc.model_id,
                "revision": enc.revision,
                "dim": enc.dim,
                "logit_scale": enc.logit_scale,
                "logit_bias": enc.logit_bias,
            }
            self._store.put(meta_key, json.dumps(meta).encode())
        else:
            meta = json.loads(cached)
        self.model_id: str = meta["model_id"]
        self.revision: str | None = meta["revision"]
        self.dim: int = int(meta["dim"])
        self.logit_scale: float = float(meta["logit_scale"])
        self.logit_bias: float = float(meta["logit_bias"])

    def _load(self) -> Any:
        if self._encoder is None:
            self._encoder = self._factory(device=self._device, **self._text_kwargs)
        return self._encoder

    def _encode(self, keys: Sequence[str], compute: Callable[[list[int]], np.ndarray]) -> Any:
        out: list[np.ndarray | None] = []
        for key in keys:
            raw = self._store.get(key)
            out.append(None if raw is None else np.frombuffer(raw, dtype="<f4").copy())
        missing = [i for i, row in enumerate(out) if row is None]
        if missing:
            fresh = np.asarray(compute(missing), dtype="<f4")
            for i, row in zip(missing, fresh, strict=True):
                self._store.put(keys[i], row.tobytes())
                out[i] = row
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([row for row in out if row is not None]).astype(np.float32)

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> Any:
        # One crop per forward pass: a cached row must not depend on its batch neighbours.
        keys = [_digest(self._crop_fingerprint, _array_digest(c)) for c in crops_bgr]
        return self._encode(
            keys,
            lambda idx: np.concatenate(
                [self._load().encode_crops([crops_bgr[i]]) for i in idx], axis=0
            ),
        )

    def encode_text(self, texts: Sequence[str]) -> Any:
        keys = [_digest(self._text_fingerprint, t) for t in texts]
        return self._encode(
            keys,
            lambda idx: np.concatenate([self._load().encode_text([texts[i]]) for i in idx], axis=0),
        )

    def close(self) -> None:
        if self._encoder is not None:
            self._encoder.unload()
        self._store.close()


class FixedLagGrounder:
    """Stand-in for `AsyncKeyframeGrounder` with a deterministic latency in frames.

    One worker that needs `lag` frames per job and a 1-slot drop-oldest queue, like the real class.
    `clock` returns the index of the frame the pipeline is currently processing.
    """

    def __init__(self, inner: Any, *, lag: int, clock: Callable[[], int]) -> None:
        if lag < 1:
            raise ValueError(f"lag must be >= 1, got {lag}")
        self._inner = inner
        self._lag = lag
        self._clock = clock
        self._running: tuple[dict[str, Any], int] | None = None
        self._pending: dict[str, Any] | None = None
        self._latest: AsyncGroundResult | None = None

    def start(self) -> None:
        return None

    def stop(self, timeout_sec: float = 5.0) -> None:
        self.reset_pending()

    def _advance(self) -> None:
        now = self._clock()
        while self._running is not None and self._running[1] <= now:
            job, done_at = self._running
            detections = list(
                self._inner.ground(
                    job["frame_bgr"], job["prompts"], score_threshold=job["score_threshold"]
                )
            )
            self._latest = AsyncGroundResult(
                frame_idx=job["frame_idx"],
                detections=detections,
                infer_ms=0.0,
                ts_ms=job["ts_ms"],
                frame_bgr=job["frame_bgr"],
            )
            self._running = None if self._pending is None else (self._pending, done_at + self._lag)
            self._pending = None

    def submit(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
        ts_ms: int = 0,
    ) -> bool:
        self._advance()
        job = {
            "frame_idx": int(frame_idx),
            "frame_bgr": frame_bgr.copy(),
            "prompts": tuple(prompts),
            "score_threshold": float(score_threshold),
            "ts_ms": int(ts_ms),
        }
        if self._running is None:
            self._running = (job, self._clock() + self._lag)
            return True
        dropped = self._pending is not None
        self._pending = job
        return not dropped

    def poll_result(self) -> AsyncGroundResult | None:
        self._advance()
        result, self._latest = self._latest, None
        return result

    def pop_last_error(self) -> Exception | None:
        return None

    def reset_pending(self) -> None:
        self._running = None
        self._pending = None
        self._latest = None


def build_pipeline_config(
    cam_id: str,
    *,
    lag: int,
    pipeline_overrides: Mapping[str, Any],
    tracker_overrides: Mapping[str, Any],
    profile: str = "default",
) -> PipelineConfig:
    factory = PROFILES[profile]
    kwargs = dict(pipeline_overrides)
    if tracker_overrides:
        base_tracker = factory(cam_id).tracker
        kwargs["tracker"] = UnifiedTrackerConfig(
            **{**base_tracker.model_dump(), **tracker_overrides}
        )
    kwargs["async_grounding"] = lag > 0
    kwargs["async_embedding"] = False
    return factory(cam_id, **kwargs)


def run_sequence(
    sequence: DavisSequence,
    config: PipelineConfig,
    *,
    lag: int,
    grounder: Any,
    encoder: Any,
    index: SemanticVideoIndex,
    vocabulary: Sequence[str],
) -> list[list[tuple[int, Box]]]:
    """Feed every frame through the pipeline; return the emitted `(track_id, box)` per frame."""
    now = 0

    def _make_async_grounder(inner: Any, **_kwargs: Any) -> FixedLagGrounder:
        return FixedLagGrounder(inner, lag=lag, clock=lambda: now)

    patch: Any = (
        mock.patch.object(hot_path, "AsyncKeyframeGrounder", _make_async_grounder)
        if lag > 0
        else nullcontext()
    )
    emitted: list[list[tuple[int, Box]]] = []
    with (
        patch,
        hot_path.HotPathPipeline(
            config,
            grounder=grounder,
            encoder=encoder,
            index=index,
            tracker_backend="rust",
            publish_jpeg=False,
        ) as pipeline,
    ):
        for now in range(len(sequence.frame_paths)):
            result = pipeline.process_frame(
                VideoFrame(
                    frame_idx=now,
                    ts_ms=int(now * 1000 / DAVIS_FPS),
                    frame_bgr=sequence.read_frame(now),
                    cam_id=sequence.name,
                ),
                vocabulary,
            )
            emitted.append([(int(t.track_id), tuple(t.xyxy)) for t in result.tracks])
    return emitted


def scratch_dir() -> tempfile.TemporaryDirectory[str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="run_", dir=CACHE_DIR)


def _git(cwd: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *argv], check=True, capture_output=True, text=True
    ).stdout.strip()


def provenance(split_path: Path = SPLIT_PATH) -> dict[str, Any]:
    """Git state of this harness and of the `ov_analytics` sources that are actually imported."""
    src_dir = Path(hot_path.__file__).resolve().parent
    out: dict[str, Any] = {}
    for name, where in (("harness", REPO_ROOT), ("ov_analytics", src_dir)):
        out[name] = {
            "sha": _git(where, "rev-parse", "HEAD"),
            "dirty": bool(_git(where, "status", "--porcelain", "--untracked-files=no")),
        }
    out["split_sha256"] = hashlib.sha256(split_path.read_bytes()).hexdigest()
    out["queries_sha256"] = hashlib.sha256(QUERIES_PATH.read_bytes()).hexdigest()
    return out


def write_artifact(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=2) + "\n")
