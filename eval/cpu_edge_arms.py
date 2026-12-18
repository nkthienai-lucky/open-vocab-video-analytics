"""Detector arms of the CPU edge benchmark (eval/davis_quality/selection_rule_cpu_edge.json).

An arm is one model at one input size and precision, with its published prompt format, behind the
`ground(frame_bgr, prompts, score_threshold=...)` interface of the pipeline.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters.edge_grounder import (
    CompiledPromptCpuGrounder,
    EdgeOpenVocabAdapter,
    ScoreMap,
    TextConditionedCpuGrounder,
)
from ov_analytics.runtime import OpenVinoMultiTensorRunner
from ov_analytics.schemas import OpenVocabDetection

MODELS = common.MODELS_DIR
EDGE_DATA = common.REPO_ROOT / "data" / "cpu-edge"
EXPORTS = EDGE_DATA / "export"
THREADS = 8
# Accuracy runs ground every frame twice, with two prompt sets, and set this so that the second call
# reuses the vision output. Latency runs never set it.
MEMOISE_VISION = False


class _LastInputMemo:
    """One-entry memo in front of a vision runner: same pixels in, same tensors out."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._key: bytes | None = None
        self._value: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def infer(self, inputs: Any, **kwargs: Any) -> Any:
        key = hashlib.sha256(np.ascontiguousarray(inputs["pixel_values"]).tobytes()).digest()
        if key != self._key:
            self._value = self._inner.infer(inputs, **kwargs)
            self._key = key
        return self._value


class PromptTemplate:
    """Formats prompts for the wrapped grounder and reports detections under the original ones."""

    estimated_vram_mb = 0

    def __init__(self, inner: Any, template: str) -> None:
        self._inner = inner
        self._template = template

    def load(self) -> None:
        self._inner.load()

    def unload(self) -> None:
        self._inner.unload()

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        formatted = [self._template.format(p) for p in prompts]
        found = self._inner.ground(frame_bgr, formatted, score_threshold=score_threshold)
        return [d.model_copy(update={"label": prompts[d.prompt_index]}) for d in found]


class Mapped:
    """A grounder whose scores are reported through a `ScoreMap` (the pipeline operating point)."""

    estimated_vram_mb = 0

    def __init__(self, inner: Any, anchors: Sequence[Sequence[float]]) -> None:
        self._inner = inner
        self._map = ScoreMap(anchors)

    def load(self) -> None:
        self._inner.load()

    def unload(self) -> None:
        self._inner.unload()

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        found = self._inner.ground(
            frame_bgr, prompts, score_threshold=self._map.raw(score_threshold)
        )
        return [d.model_copy(update={"conf": self._map.reported(d.conf)}) for d in found]


EDGE_GROUNDER_SOURCE = common.REPO_ROOT / "src" / "ov_analytics" / "adapters" / "edge_grounder.py"


def code_key(source: Path | None = None) -> str:
    """Digest of the grounder source: cached detections and checkpoints must not outlive it."""
    return hashlib.sha256((source or EDGE_GROUNDER_SOURCE).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Arm:
    description: str
    files: tuple[Path, ...]
    build: Callable[[int], Any]
    # Anything else that decides what the arm computes: profile settings, tokenizer.
    identity: Callable[[], bytes] | None = None

    def strict_fingerprint(self) -> str:
        """`fingerprint()` plus `identity()` and the grounder source: what a new freeze records.

        The first freeze (`d93d1b1`) recorded only `fingerprint()`, so its profile, tokenizer and
        source were not enforced at test time.
        """
        h = hashlib.sha256()
        h.update(self.fingerprint().encode())
        h.update(b"" if self.identity is None else self.identity())
        h.update(code_key().encode())
        return h.hexdigest()

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.description.encode())
        for path in self.files:
            with path.open("rb") as fh:
                h.update(hashlib.file_digest(fh, "sha256").digest())
        return h.hexdigest()


def _owlvit(xml: Path, template: str | None) -> Callable[[int], Any]:
    def build(threads: int) -> Any:
        runner: Any = OpenVinoMultiTensorRunner(
            xml,
            performance_hint="LATENCY",
            num_threads=threads,
            enable_hyper_threading=False,
            verify_sha256=True,
            strict_meta=True,
        )
        if MEMOISE_VISION:
            runner = _LastInputMemo(runner)
        adapter = EdgeOpenVocabAdapter(device="cpu", estimated_vram_mb=0, vision_runner=runner)
        return adapter if template is None else PromptTemplate(adapter, template)

    return build


def _owlvit_arm(description: str, stem: str, template: str | None) -> Arm:
    xml = MODELS / f"{stem}.xml"
    if not xml.is_file():
        xml = EXPORTS / f"{stem}.xml"
    return Arm(description, (xml, xml.with_suffix(".bin")), _owlvit(xml, template))


CARD = "a photo of {}"

_ARMS: dict[str, Callable[[], Arm]] = {
    "owlvit768_shipped": lambda: _owlvit_arm(
        "owlvit-base-patch32 768x768 OpenVINO FP32, prompts as the pipeline passes them",
        "owlvit_base_patch32_vision",
        None,
    ),
    "owlvit768_card": lambda: _owlvit_arm(
        "owlvit-base-patch32 768x768 OpenVINO FP32, model-card prompts ('a photo of a person')",
        "owlvit_base_patch32_vision",
        CARD,
    ),
    "owlvit512_card": lambda: _owlvit_arm(
        "owlvit-base-patch32 512x512 OpenVINO FP32, model-card prompts",
        "owlvit_base_patch32_512_vision",
        CARD,
    ),
    "owlvit768_int8_card": lambda: _owlvit_arm(
        "owlvit-base-patch32 768x768 OpenVINO INT8 PTQ, model-card prompts",
        "owlvit_base_patch32_vision_int8",
        CARD,
    ),
}


def _omdet_arm(description: str, suffix: str) -> Arm:
    root = EXPORTS / "omdet640"
    metas = sorted(p for p in root.glob("*.json") if not p.name.endswith(".meta.json"))
    files = tuple(
        f
        for meta in metas
        for f in (
            meta.with_name(f"{meta.stem}{suffix}.xml"),
            meta.with_name(f"{meta.stem}{suffix}.bin"),
        )
    )

    def build(threads: int) -> Any:
        return CompiledPromptCpuGrounder(root, num_threads=threads, suffix=suffix)

    return Arm(description, files, build)


_ARMS["omdet640_fp32"] = lambda: _omdet_arm(
    "OmDet-Turbo Swin-T 640x640 OpenVINO FP32, prompt set compiled into the graph", ""
)
_ARMS["omdet640_int8"] = lambda: _omdet_arm(
    "OmDet-Turbo Swin-T 640x640 OpenVINO INT8 PTQ, prompt set compiled into the graph", "_int8"
)


def _student_arm(dirname: str) -> Arm:
    root = EXPORTS / dirname
    profile = json.loads((root / "profile.json").read_text(encoding="utf-8"))
    files = tuple(
        root / name
        for key in ("detector", "text_encoder")
        for name in (str(profile[key]), str(Path(profile[key]).with_suffix(".bin")))
    )

    def build(threads: int) -> Any:
        return TextConditionedCpuGrounder(root, num_threads=threads, raw_scores=True)

    def identity() -> bytes:
        return student_identity(root)

    size, precision = profile["input_size"], str(profile["precision"]).upper()
    run = profile["provenance"]["run"]
    base = "D-FINE-S" if "small" in profile["provenance"]["base_model"] else "D-FINE-N"
    return Arm(
        f"text-conditioned {base} student ({run}) {size}x{size} OpenVINO {precision}",
        files,
        build,
        identity,
    )


def student_identity(root: Path) -> bytes:
    """Profile without its score map (set after export) and the tokenizer files, as bytes."""
    profile = json.loads((root / "profile.json").read_text(encoding="utf-8"))
    for key in ("score_map", "score_map_source"):
        profile.pop(key, None)
    parts = [json.dumps(profile, sort_keys=True).encode()]
    for path in sorted((root / "tokenizer").iterdir()):
        parts.append(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return b"".join(parts)


def _register_exported_students() -> None:
    for profile in sorted(EXPORTS.glob("*/profile.json")):
        dirname = profile.parent.name
        _ARMS[dirname] = lambda d=dirname: _student_arm(d)  # type: ignore[misc]


def shard_of(names: Sequence[str], spec: str | None) -> list[str]:
    """Videos of shard `i/n`, balanced by frame count. All of `names` if `spec` is None."""
    ordered = sorted(names)
    if spec is None:
        return ordered
    index, count = (int(part) for part in spec.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard must be i/n with 0 <= i < n, got {spec!r}")
    frames = {name: len(common.load_sequence(name).frame_paths) for name in ordered}
    shards: list[list[str]] = [[] for _ in range(count)]
    load = [0] * count
    for name in sorted(ordered, key=lambda n: (-frames[n], n)):
        target = load.index(min(load))
        shards[target].append(name)
        load[target] += frames[name]
    return sorted(shards[index])


def register(name: str, factory: Callable[[], Arm]) -> None:
    _ARMS[name] = factory


_register_exported_students()


def arm_names() -> list[str]:
    return sorted(_ARMS)


def get_arm(name: str) -> Arm:
    try:
        return _ARMS[name]()
    except KeyError:
        raise ValueError(f"unknown arm {name!r}; known: {', '.join(arm_names())}") from None
