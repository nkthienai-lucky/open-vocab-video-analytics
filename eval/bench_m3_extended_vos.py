"""Extended VOS evaluation harness for SA-V, LVOS v2, and Ref-YouTube-VOS.

Strictly adheres to Layer 2 TID251 boundaries (zero direct torch/transformers/PIL imports).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from eval.bench_m3_sam2_tracking import _read_png_index_mask
from ov_analytics.masks.rle import compute_j_and_f, decode_mask_rle
from ov_analytics.schemas import BoxPromptSpec, OpenVocabDetection, PromptSpec, TrackMaskRecord


class MaskTrackerProtocol(Protocol):
    """Minimal streaming mask tracker interface satisfied by Sam2VideoTrackerAdapter."""

    def start_session(
        self,
        session_id: str,
        first_frame_bgr: np.ndarray,
        prompts: Mapping[int, PromptSpec],
        *,
        frame_idx: int = 0,
        ts_ms: int = 0,
    ) -> dict[int, TrackMaskRecord]: ...

    def propagate_frame(
        self,
        session_id: str,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> dict[int, TrackMaskRecord]: ...

    def end_session(self, session_id: str) -> None: ...


class PromptGrounderProtocol(Protocol):
    """Minimal open-vocab grounder interface used by Ref-YouTube-VOS referring evaluation."""

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]: ...


@dataclass(frozen=True, slots=True)
class ExtendedVosSequence:
    """Normalized VOS sequence descriptor across SA-V, LVOS v2, and Ref-YouTube-VOS."""

    dataset: str
    seq_id: str
    frame_paths: tuple[Path, ...]
    ann_paths_by_stem: Mapping[str, Path] = field(default_factory=dict)
    per_obj_ann_paths: Mapping[int, Mapping[str, Path]] = field(default_factory=dict)
    referring_prompt: str | None = None
    target_obj_id: int | None = None


_ARCHIVE_HINTS: dict[str, str] = {
    "sav": (
        "SA-V (Segment Anything Video val): download officially from "
        "https://ai.meta.com/datasets/segment-anything-video "
        "(layout: <data-dir>/JPEGImages_24fps/<seq>/*.jpg and "
        "<data-dir>/Annotations_6fps/<seq>/<obj_id>/*.png, or flat JPEGImages/ + Annotations/)."
    ),
    "lvos_v2": (
        "LVOS v2 (val): download from https://github.com/LingyiHongfd/LVOS "
        "(layout: <data-dir>/val/JPEGImages/<seq>/*.jpg and "
        "<data-dir>/val/Annotations/<seq>/*.png)."
    ),
    "ref_youtube_vos": (
        "Ref-YouTube-VOS (split with public Annotations): download from official YouTube-VOS "
        "archive (layout: <data-dir>/meta_expressions.json, <data-dir>/JPEGImages/<seq>/*.jpg, "
        "and <data-dir>/Annotations/<seq>/*.png)."
    ),
}


def _resolve_pair_dirs(data_dir: Path, candidates: Sequence[tuple[str, str]]) -> tuple[Path, Path]:
    for img_rel, ann_rel in candidates:
        img_root = data_dir / img_rel
        ann_root = data_dir / ann_rel
        if img_root.is_dir() and ann_root.is_dir():
            return img_root, ann_root
    expected = ", ".join(f"({i}, {a})" for i, a in candidates)
    raise FileNotFoundError(f"Missing image/annotation directories under {data_dir}: {expected}")


def _collect_frame_images(seq_dir: Path) -> tuple[Path, ...]:
    files = sorted(
        p
        for p in seq_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    return tuple(files)


def _collect_ann_map(ann_dir: Path) -> dict[str, Path]:
    return {
        p.stem: p for p in sorted(ann_dir.iterdir()) if p.is_file() and p.suffix.lower() == ".png"
    }


def _read_binary_mask(png_path: Path) -> np.ndarray:
    """Decode binary/0-255/1-bit PNG mask into {0, 1} uint8 array."""
    arr = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if arr is not None:
        if arr.ndim == 3:
            arr = np.max(arr, axis=2)
        return (arr > 0).astype(np.uint8)
    return (_read_png_index_mask(png_path) > 0).astype(np.uint8)


def _validate_max_seqs(max_seqs: int | None) -> None:
    if max_seqs is not None and max_seqs < 1:
        raise ValueError(f"max_seqs must be >= 1 when set, got {max_seqs}")


def load_sav_sequences(data_dir: Path, *, max_seqs: int | None = None) -> list[ExtendedVosSequence]:
    """Load SA-V sequences supporting per-object Annotations_6fps/<seq>/<obj_id>/ layout."""
    _validate_max_seqs(max_seqs)
    img_root, ann_root = _resolve_pair_dirs(
        data_dir,
        [("JPEGImages_24fps", "Annotations_6fps"), ("JPEGImages", "Annotations")],
    )
    out: list[ExtendedVosSequence] = []
    for seq_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
        ann_seq_dir = ann_root / seq_dir.name
        if not ann_seq_dir.is_dir():
            continue
        frames = _collect_frame_images(seq_dir)
        if len(frames) < 2:
            continue

        obj_subdirs = sorted(p for p in ann_seq_dir.iterdir() if p.is_dir())
        if obj_subdirs:
            per_obj: dict[int, dict[str, Path]] = {}
            for fallback_idx, obj_dir in enumerate(obj_subdirs, start=1):
                ann_map = _collect_ann_map(obj_dir)
                if not ann_map:
                    continue
                try:
                    raw_oid = int(obj_dir.name)
                    oid = raw_oid + 1 if raw_oid == 0 else raw_oid
                except ValueError:
                    oid = fallback_idx
                while oid in per_obj:
                    oid += 1
                per_obj[oid] = ann_map
            if not per_obj:
                continue
            out.append(
                ExtendedVosSequence(
                    dataset="sav",
                    seq_id=seq_dir.name,
                    frame_paths=frames,
                    per_obj_ann_paths=per_obj,
                )
            )
        else:
            anns = _collect_ann_map(ann_seq_dir)
            if not anns:
                continue
            out.append(
                ExtendedVosSequence(
                    dataset="sav",
                    seq_id=seq_dir.name,
                    frame_paths=frames,
                    ann_paths_by_stem=anns,
                )
            )
        if max_seqs is not None and len(out) >= max_seqs:
            break
    return out


def load_lvos_sequences(
    data_dir: Path, *, max_seqs: int | None = None
) -> list[ExtendedVosSequence]:
    """Load LVOS v2 validation sequences (val/JPEGImages, JPEGImages, and valid/ layouts)."""
    _validate_max_seqs(max_seqs)
    img_root, ann_root = _resolve_pair_dirs(
        data_dir,
        [
            ("val/JPEGImages", "val/Annotations"),
            ("JPEGImages", "Annotations"),
            ("valid/JPEGImages", "valid/Annotations"),
        ],
    )
    out: list[ExtendedVosSequence] = []
    for seq_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
        ann_dir = ann_root / seq_dir.name
        if not ann_dir.is_dir():
            continue
        frames = _collect_frame_images(seq_dir)
        anns = _collect_ann_map(ann_dir)
        if len(frames) < 2 or not anns:
            continue
        out.append(
            ExtendedVosSequence(
                dataset="lvos_v2",
                seq_id=seq_dir.name,
                frame_paths=frames,
                ann_paths_by_stem=anns,
            )
        )
        if max_seqs is not None and len(out) >= max_seqs:
            break
    return out


def _resolve_ref_yt_paths(data_dir: Path) -> tuple[Path, Path, Path]:
    candidates = [
        (data_dir / "meta_expressions.json", data_dir / "JPEGImages", data_dir / "Annotations"),
        (
            data_dir / "valid" / "meta_expressions.json",
            data_dir / "valid" / "JPEGImages",
            data_dir / "valid" / "Annotations",
        ),
        (
            data_dir / "meta_expressions" / "valid" / "meta_expressions.json",
            data_dir / "valid" / "JPEGImages",
            data_dir / "valid" / "Annotations",
        ),
        (
            data_dir / "meta_expressions" / "val" / "meta_expressions.json",
            data_dir / "val" / "JPEGImages",
            data_dir / "val" / "Annotations",
        ),
        (
            data_dir / "meta_expressions" / "train" / "meta_expressions.json",
            data_dir / "train" / "JPEGImages",
            data_dir / "train" / "Annotations",
        ),
    ]
    for meta_path, img_root, ann_root in candidates:
        if meta_path.is_file() and img_root.is_dir():
            return meta_path, img_root, ann_root
    raise FileNotFoundError(
        f"Missing Ref-YouTube-VOS meta_expressions.json / JPEGImages under {data_dir}"
    )


def load_ref_youtube_vos_sequences(
    data_dir: Path,
    *,
    max_seqs: int | None = None,
) -> list[ExtendedVosSequence]:
    """Load Ref-YouTube-VOS expression-grounded sequences with verified GT annotations."""
    _validate_max_seqs(max_seqs)
    meta_path, img_root, ann_root = _resolve_ref_yt_paths(data_dir)
    if not ann_root.is_dir():
        raise FileNotFoundError(
            f"Missing Ref-YouTube-VOS GT Annotations directory at {ann_root}; "
            "splits without ground-truth PNG masks cannot be locally evaluated for J&F."
        )

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    videos = raw_meta.get("videos", {})
    if not isinstance(videos, dict):
        raise ValueError(f"Expected 'videos' mapping in {meta_path}")

    out: list[ExtendedVosSequence] = []
    for vid_id in sorted(videos):
        entry = videos[vid_id]
        if not isinstance(entry, dict):
            continue
        seq_img_dir = img_root / str(vid_id)
        seq_ann_dir = ann_root / str(vid_id)
        if not seq_img_dir.is_dir() or not seq_ann_dir.is_dir():
            continue
        frames = _collect_frame_images(seq_img_dir)
        listed_frames = entry.get("frames")
        if isinstance(listed_frames, list) and listed_frames:
            allowed_stems = {str(s) for s in listed_frames}
            filtered = tuple(p for p in frames if p.stem in allowed_stems)
            if filtered:
                frames = filtered
        anns = _collect_ann_map(seq_ann_dir)
        if len(frames) < 2 or not anns:
            continue
        exps = entry.get("expressions", {})
        if not isinstance(exps, dict):
            continue
        for exp_id in sorted(exps):
            exp_obj = exps[exp_id]
            if not isinstance(exp_obj, dict):
                continue
            prompt = str(exp_obj.get("exp", "")).strip()
            if not prompt:
                continue
            raw_obj_id = exp_obj.get("obj_id")
            target_oid = int(raw_obj_id) if raw_obj_id is not None else None
            out.append(
                ExtendedVosSequence(
                    dataset="ref_youtube_vos",
                    seq_id=f"{vid_id}:{exp_id}",
                    frame_paths=frames,
                    ann_paths_by_stem=anns,
                    referring_prompt=prompt,
                    target_obj_id=target_oid,
                )
            )
            if max_seqs is not None and len(out) >= max_seqs:
                return out
    if not out:
        raise ValueError(
            f"No Ref-YouTube-VOS sequences with paired Annotations found under {data_dir}"
        )
    return out


def _box_from_binary_mask(mask_bin: np.ndarray, label: str) -> BoxPromptSpec | None:
    ys, xs = np.nonzero(mask_bin > 0)
    if len(xs) == 0:
        return None
    return BoxPromptSpec(
        xyxy=(
            float(int(xs.min())),
            float(int(ys.min())),
            float(int(xs.max()) + 1),
            float(int(ys.max()) + 1),
        ),
        label=label,
    )


def _prompts_from_indexed_mask(gt_idx: np.ndarray, prefix: str) -> dict[int, PromptSpec]:
    prompts: dict[int, PromptSpec] = {}
    for oid in sorted(int(v) for v in np.unique(gt_idx) if int(v) > 0):
        box = _box_from_binary_mask(gt_idx == oid, f"{prefix}_{oid}")
        if box is not None:
            prompts[oid] = box
    return prompts


def _gt_masks_for_frame(
    seq: ExtendedVosSequence,
    stem: str,
    oids: Sequence[int],
) -> dict[int, np.ndarray]:
    if seq.per_obj_ann_paths:
        out: dict[int, np.ndarray] = {}
        for oid in oids:
            p = seq.per_obj_ann_paths.get(oid, {}).get(stem)
            if p is not None:
                out[oid] = _read_binary_mask(p)
        return out

    ann_path = seq.ann_paths_by_stem.get(stem)
    if ann_path is None:
        return {}
    gt_idx = _read_png_index_mask(ann_path)
    return {oid: (gt_idx == oid).astype(np.uint8) for oid in oids}


def _find_seed_index(seq: ExtendedVosSequence, frames: Sequence[Path]) -> int:
    if seq.per_obj_ann_paths:
        ann_stems = {stem for obj_map in seq.per_obj_ann_paths.values() for stem in obj_map}
    else:
        ann_stems = set(seq.ann_paths_by_stem)
    for idx, fpath in enumerate(frames):
        if fpath.stem in ann_stems:
            return idx
    return 0


def evaluate_vos_sequence(
    seq: ExtendedVosSequence,
    tracker: MaskTrackerProtocol,
    *,
    grounder: PromptGrounderProtocol | None = None,
    max_frames: int | None = None,
    score_threshold: float = 0.15,
) -> dict[str, Any]:
    """Run mask tracking over a single VOS sequence and compute J, F, and J&F."""
    if max_frames is not None and max_frames < 2:
        raise ValueError(f"max_frames must be >= 2 when set, got {max_frames}")
    frames_sliced = seq.frame_paths[:max_frames] if max_frames is not None else seq.frame_paths
    if len(frames_sliced) < 2:
        raise ValueError(f"Sequence '{seq.seq_id}' has fewer than 2 frames")

    if seq.referring_prompt is not None and grounder is None:
        raise ValueError(
            f"Sequence '{seq.seq_id}' defines referring_prompt; grounder must not be None"
        )

    seed_idx = 0 if seq.referring_prompt is not None else _find_seed_index(seq, frames_sliced)
    frames_to_run = frames_sliced[seed_idx:]
    if len(frames_to_run) < 2:
        return {
            "seq_id": seq.seq_id,
            "frames_processed": 0,
            "evaluated_frames": 0,
            "j_mean": 0.0,
            "f_mean": 0.0,
            "j_and_f_mean": 0.0,
            "skipped": True,
        }

    frame0 = cv2.imread(str(frames_to_run[0]))
    if frame0 is None:
        raise FileNotFoundError(f"Failed to read frame 0: {frames_to_run[0]}")

    prompts: dict[int, PromptSpec] = {}
    if seq.referring_prompt is not None:
        assert grounder is not None
        dets = grounder.ground(frame0, [seq.referring_prompt], score_threshold=score_threshold)
        target_oid = seq.target_obj_id if seq.target_obj_id is not None else 1
        if dets:
            best = max(dets, key=lambda d: d.conf)
            prompts[target_oid] = BoxPromptSpec(xyxy=best.xyxy, label=seq.referring_prompt)
        else:
            eval_stems = sum(1 for fp in frames_to_run[1:] if fp.stem in seq.ann_paths_by_stem)
            if eval_stems > 0:
                return {
                    "seq_id": seq.seq_id,
                    "frames_processed": len(frames_to_run),
                    "evaluated_frames": eval_stems,
                    "j_mean": 0.0,
                    "f_mean": 0.0,
                    "j_and_f_mean": 0.0,
                    "fps": 0.0,
                    "skipped": False,
                }
            return {
                "seq_id": seq.seq_id,
                "frames_processed": 0,
                "evaluated_frames": 0,
                "j_mean": 0.0,
                "f_mean": 0.0,
                "j_and_f_mean": 0.0,
                "skipped": True,
            }
    elif seq.per_obj_ann_paths:
        stem0 = frames_to_run[0].stem
        for oid, obj_map in sorted(seq.per_obj_ann_paths.items()):
            ann_p = obj_map.get(stem0)
            if ann_p is None:
                continue
            box = _box_from_binary_mask(_read_binary_mask(ann_p), f"{seq.seq_id}_{oid}")
            if box is not None:
                prompts[oid] = box
    else:
        ann0_path = seq.ann_paths_by_stem.get(frames_to_run[0].stem)
        if ann0_path is not None:
            gt0 = _read_png_index_mask(ann0_path)
            prompts = _prompts_from_indexed_mask(gt0, seq.seq_id)

    if not prompts:
        return {
            "seq_id": seq.seq_id,
            "frames_processed": 0,
            "evaluated_frames": 0,
            "j_mean": 0.0,
            "f_mean": 0.0,
            "j_and_f_mean": 0.0,
            "skipped": True,
        }

    sid = f"{seq.dataset}:{seq.seq_id}"
    t0 = time.perf_counter()
    prompt_oids = sorted(prompts)
    per_obj_j: dict[int, list[float]] = {oid: [] for oid in prompt_oids}
    per_obj_f: dict[int, list[float]] = {oid: [] for oid in prompt_oids}
    evaluated_frames = 0
    try:
        tracker.start_session(sid, frame0, prompts, frame_idx=0, ts_ms=0)
        for fidx in range(1, len(frames_to_run)):
            fpath = frames_to_run[fidx]
            frame = cv2.imread(str(fpath))
            if frame is None:
                raise FileNotFoundError(f"Failed to read frame {fidx}: {fpath}")
            recs = tracker.propagate_frame(sid, frame, frame_idx=fidx, ts_ms=fidx * 40)
            gt_by_oid = _gt_masks_for_frame(seq, fpath.stem, prompt_oids)
            if not gt_by_oid:
                continue
            evaluated_frames += 1
            h, w = frame.shape[:2]
            empty_pred = np.zeros((h, w), dtype=np.uint8)
            for oid, gt_u8 in gt_by_oid.items():
                rec = recs.get(oid)
                pred_u8 = decode_mask_rle(rec.mask_rle) if rec is not None else empty_pred
                j_val, f_val, _ = compute_j_and_f(pred_u8, gt_u8)
                per_obj_j[oid].append(j_val)
                per_obj_f[oid].append(f_val)
    finally:
        tracker.end_session(sid)

    elapsed_sec = max(time.perf_counter() - t0, 1e-6)
    obj_jf: list[float] = []
    obj_j: list[float] = []
    obj_f: list[float] = []
    for oid in prompt_oids:
        if not per_obj_j[oid]:
            continue
        jm = float(np.mean(per_obj_j[oid]))
        fm = float(np.mean(per_obj_f[oid]))
        obj_j.append(jm)
        obj_f.append(fm)
        obj_jf.append(0.5 * (jm + fm))

    return {
        "seq_id": seq.seq_id,
        "frames_processed": len(frames_to_run),
        "evaluated_frames": evaluated_frames,
        "j_mean": round(float(np.mean(obj_j)) if obj_j else 0.0, 4),
        "f_mean": round(float(np.mean(obj_f)) if obj_f else 0.0, 4),
        "j_and_f_mean": round(float(np.mean(obj_jf)) if obj_jf else 0.0, 4),
        "fps": round(len(frames_to_run) / elapsed_sec, 2),
        "skipped": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extended VOS Benchmark Harness (SA-V, LVOS v2, Ref-YouTube-VOS)"
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sav", "lvos_v2", "ref_youtube_vos"),
    )
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.max_seqs is not None and args.max_seqs < 1:
        print(f"Invalid --max-seqs={args.max_seqs}; must be >= 1", file=sys.stderr)
        return 2
    if args.max_frames is not None and args.max_frames < 2:
        print(f"Invalid --max-frames={args.max_frames}; must be >= 2", file=sys.stderr)
        return 2
    if not args.data_dir.exists():
        print(
            f"[benchmark skipped] Missing dataset directory: {args.data_dir}\n"
            f"{_ARCHIVE_HINTS[args.dataset]}",
            file=sys.stderr,
        )
        return 2

    try:
        if args.dataset == "sav":
            seqs = load_sav_sequences(args.data_dir, max_seqs=args.max_seqs)
        elif args.dataset == "lvos_v2":
            seqs = load_lvos_sequences(args.data_dir, max_seqs=args.max_seqs)
        else:
            seqs = load_ref_youtube_vos_sequences(args.data_dir, max_seqs=args.max_seqs)
    except (FileNotFoundError, ValueError) as exc:
        print(
            f"[benchmark skipped] {exc}\n{_ARCHIVE_HINTS[args.dataset]}",
            file=sys.stderr,
        )
        return 2

    if not seqs:
        print(
            f"No valid {args.dataset} sequences found under {args.data_dir}\n"
            f"{_ARCHIVE_HINTS[args.dataset]}",
            file=sys.stderr,
        )
        return 2

    from ov_analytics.adapters import Owlv2Adapter, Sam2VideoTrackerAdapter
    from ov_analytics.runtime import NvmlGpuProbe, VramBudgetGovernor
    from ov_analytics.schemas import VramBudgetConfig

    probe = NvmlGpuProbe(device_index=0)
    gov = VramBudgetGovernor(VramBudgetConfig(), probe=probe)
    tracker = Sam2VideoTrackerAdapter(estimated_vram_mb=1800, governor=gov)
    grounder = (
        Owlv2Adapter(estimated_vram_mb=800, governor=gov)
        if args.dataset == "ref_youtube_vos"
        else None
    )

    try:
        tracker.load()
        if grounder is not None:
            grounder.load()
        per_seq = [
            evaluate_vos_sequence(seq, tracker, grounder=grounder, max_frames=args.max_frames)
            for seq in seqs
        ]
    finally:
        tracker.unload()
        if grounder is not None:
            grounder.unload()

    active = [s for s in per_seq if not s["skipped"] and s["evaluated_frames"] > 0]
    summary = {
        "dataset": args.dataset,
        "sequences_evaluated": len(active),
        "j_mean": round(float(np.mean([s["j_mean"] for s in active])) if active else 0.0, 4),
        "f_mean": round(float(np.mean([s["f_mean"] for s in active])) if active else 0.0, 4),
        "j_and_f_mean": round(
            float(np.mean([s["j_and_f_mean"] for s in active])) if active else 0.0, 4
        ),
        "sequences": per_seq,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
