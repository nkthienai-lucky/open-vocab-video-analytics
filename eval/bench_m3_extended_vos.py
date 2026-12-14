"""Extended VOS evaluation harness for SA-V, LVOS v2, and Ref-YouTube-VOS.

Strictly adheres to Layer 2 TID251 boundaries (zero direct torch/transformers/PIL imports).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    ann_paths_by_stem: Mapping[str, Path]
    referring_prompt: str | None = None
    target_obj_id: int | None = None


_ARCHIVE_HINTS: dict[str, str] = {
    "sav": (
        "SA-V (Segment Anything Video val): download officially from "
        "https://ai.meta.com/datasets/segment-anything-video "
        "(layout: <data-dir>/JPEGImages_24fps/<seq>/*.jpg and "
        "<data-dir>/Annotations_6fps/<seq>/*.png, or JPEGImages/ + Annotations/)."
    ),
    "lvos_v2": (
        "LVOS v2 (val): download from https://github.com/LingyiHongfd/LVOS "
        "(layout: <data-dir>/JPEGImages/<seq>/*.jpg and <data-dir>/Annotations/<seq>/*.png)."
    ),
    "ref_youtube_vos": (
        "Ref-YouTube-VOS (valid): download from official YouTube-VOS challenge archive "
        "(layout: <data-dir>/meta_expressions.json, <data-dir>/JPEGImages/<seq>/*.jpg, "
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


def _load_paired_sequences(
    dataset: str,
    data_dir: Path,
    dir_candidates: Sequence[tuple[str, str]],
    *,
    max_seqs: int | None = None,
) -> list[ExtendedVosSequence]:
    img_root, ann_root = _resolve_pair_dirs(data_dir, dir_candidates)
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
                dataset=dataset,
                seq_id=seq_dir.name,
                frame_paths=frames,
                ann_paths_by_stem=anns,
            )
        )
        if max_seqs is not None and len(out) >= max_seqs:
            break
    return out


def load_sav_sequences(data_dir: Path, *, max_seqs: int | None = None) -> list[ExtendedVosSequence]:
    """Load SA-V validation sequences supporting both 24fps/6fps and standard layouts."""
    return _load_paired_sequences(
        "sav",
        data_dir,
        [("JPEGImages_24fps", "Annotations_6fps"), ("JPEGImages", "Annotations")],
        max_seqs=max_seqs,
    )


def load_lvos_sequences(
    data_dir: Path, *, max_seqs: int | None = None
) -> list[ExtendedVosSequence]:
    """Load LVOS v2 validation sequences from JPEGImages/ + Annotations/."""
    return _load_paired_sequences(
        "lvos_v2",
        data_dir,
        [("JPEGImages", "Annotations"), ("valid/JPEGImages", "valid/Annotations")],
        max_seqs=max_seqs,
    )


def load_ref_youtube_vos_sequences(
    data_dir: Path,
    *,
    max_seqs: int | None = None,
) -> list[ExtendedVosSequence]:
    """Load Ref-YouTube-VOS expression-grounded sequences from meta_expressions.json."""
    meta_path = data_dir / "meta_expressions.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta_expressions.json at {meta_path}")
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    videos = raw_meta.get("videos", {})
    if not isinstance(videos, dict):
        raise ValueError(f"Expected 'videos' mapping in {meta_path}")

    img_root = data_dir / "JPEGImages"
    ann_root = data_dir / "Annotations"
    out: list[ExtendedVosSequence] = []
    for vid_id in sorted(videos):
        entry = videos[vid_id]
        if not isinstance(entry, dict):
            continue
        seq_img_dir = img_root / str(vid_id)
        if not seq_img_dir.is_dir():
            continue
        frames = _collect_frame_images(seq_img_dir)
        if len(frames) < 2:
            continue
        seq_ann_dir = ann_root / str(vid_id)
        anns = _collect_ann_map(seq_ann_dir) if seq_ann_dir.is_dir() else {}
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
    return out


def _prompts_from_gt_mask(gt_idx: np.ndarray, prefix: str) -> dict[int, PromptSpec]:
    prompts: dict[int, PromptSpec] = {}
    for oid in sorted(int(v) for v in np.unique(gt_idx) if int(v) > 0):
        ys, xs = np.nonzero(gt_idx == oid)
        if len(xs) == 0:
            continue
        prompts[oid] = BoxPromptSpec(
            xyxy=(
                float(int(xs.min())),
                float(int(ys.min())),
                float(int(xs.max()) + 1),
                float(int(ys.max()) + 1),
            ),
            label=f"{prefix}_{oid}",
        )
    return prompts


def evaluate_vos_sequence(
    seq: ExtendedVosSequence,
    tracker: MaskTrackerProtocol,
    *,
    grounder: PromptGrounderProtocol | None = None,
    max_frames: int | None = None,
    score_threshold: float = 0.15,
) -> dict[str, Any]:
    """Run mask tracking over a single VOS sequence and compute J, F, and J&F."""
    frames_to_run = seq.frame_paths[:max_frames] if max_frames is not None else seq.frame_paths
    if len(frames_to_run) < 2:
        raise ValueError(f"Sequence '{seq.seq_id}' has fewer than 2 frames")

    frame0 = cv2.imread(str(frames_to_run[0]))
    if frame0 is None:
        raise FileNotFoundError(f"Failed to read frame 0: {frames_to_run[0]}")

    prompts: dict[int, PromptSpec] = {}
    if seq.referring_prompt is not None and grounder is not None:
        dets = grounder.ground(frame0, [seq.referring_prompt], score_threshold=score_threshold)
        if dets:
            best = max(dets, key=lambda d: d.conf)
            oid = seq.target_obj_id if seq.target_obj_id is not None else 1
            prompts[oid] = BoxPromptSpec(xyxy=best.xyxy, label=seq.referring_prompt)
    else:
        ann0_path = seq.ann_paths_by_stem.get(frames_to_run[0].stem)
        if ann0_path is not None:
            gt0 = _read_png_index_mask(ann0_path)
            prompts = _prompts_from_gt_mask(gt0, seq.seq_id)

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
    per_obj_j: dict[int, list[float]] = {oid: [] for oid in prompts}
    per_obj_f: dict[int, list[float]] = {oid: [] for oid in prompts}
    evaluated_frames = 0
    try:
        tracker.start_session(sid, frame0, prompts, frame_idx=0, ts_ms=0)
        for fidx in range(1, len(frames_to_run)):
            fpath = frames_to_run[fidx]
            frame = cv2.imread(str(fpath))
            if frame is None:
                raise FileNotFoundError(f"Failed to read frame {fidx}: {fpath}")
            recs = tracker.propagate_frame(sid, frame, frame_idx=fidx, ts_ms=fidx * 40)
            ann_path = seq.ann_paths_by_stem.get(fpath.stem)
            if ann_path is None:
                continue
            gt_idx = _read_png_index_mask(ann_path)
            frame_evaluated = False
            for oid, rec in recs.items():
                if oid not in per_obj_j:
                    continue
                pred_u8 = decode_mask_rle(rec.mask_rle)
                gt_u8 = (gt_idx == oid).astype(np.uint8)
                j_val, f_val, _ = compute_j_and_f(pred_u8, gt_u8)
                per_obj_j[oid].append(j_val)
                per_obj_f[oid].append(f_val)
                frame_evaluated = True
            if frame_evaluated:
                evaluated_frames += 1
    finally:
        tracker.end_session(sid)

    elapsed_sec = max(time.perf_counter() - t0, 1e-6)
    obj_jf: list[float] = []
    obj_j: list[float] = []
    obj_f: list[float] = []
    for oid in prompts:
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


def main() -> int:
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
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(
            f"[benchmark skipped] Missing dataset directory: {args.data_dir}\n"
            f"{_ARCHIVE_HINTS[args.dataset]}",
            file=sys.stderr,
        )
        return 2

    from ov_analytics.adapters import Owlv2Adapter, Sam2VideoTrackerAdapter
    from ov_analytics.runtime import NvmlGpuProbe, VramBudgetGovernor
    from ov_analytics.schemas import VramBudgetConfig

    if args.dataset == "sav":
        seqs = load_sav_sequences(args.data_dir, max_seqs=args.max_seqs)
    elif args.dataset == "lvos_v2":
        seqs = load_lvos_sequences(args.data_dir, max_seqs=args.max_seqs)
    else:
        seqs = load_ref_youtube_vos_sequences(args.data_dir, max_seqs=args.max_seqs)

    if not seqs:
        print(f"No valid {args.dataset} sequences found under {args.data_dir}", file=sys.stderr)
        return 2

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
