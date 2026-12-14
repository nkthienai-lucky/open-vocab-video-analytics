"""Real RTX 5060 3-way ablation & 3-tier governor soak for M4 SmolVLM2 + Distillation."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters import Sam2VideoTrackerAdapter, Siglip2Encoder, SmolVLM2Adapter
from ov_analytics.index.semantic_store import SemanticVideoIndex, calibrated_sigmoid_score
from ov_analytics.pipeline import (
    AsyncVlmWorker,
    DistillationSample,
    DistillationTrainer,
    DistilledEventStudent,
    EventEvalMetrics,
    compute_event_metrics,
)
from ov_analytics.runtime import NvmlGpuProbe, VramBudgetGovernor
from ov_analytics.schemas import BoxPromptSpec, VlmVerificationOutput, VramBudgetConfig

# 30 DAVIS-2017 val sequences in disjoint semantic super-groups (no hard-negative leakage).
_SEQUENCE_CATALOG: dict[str, tuple[str, str]] = {
    "bike-packing": ("two_wheelers", "a person with a bicycle"),
    "blackswan": ("aquatic_animals", "a black swan on water"),
    "bmx-trees": ("two_wheelers", "a person on a BMX bike"),
    "breakdance": ("human_motion", "a person breakdancing"),
    "camel": ("hoofed_animals", "a camel walking"),
    "car-roundabout": ("cars", "a car driving on a road"),
    "car-shadow": ("cars", "a car driving on pavement"),
    "cows": ("hoofed_animals", "cows in a grass field"),
    "dance-twirl": ("human_motion", "a person dancing outdoors"),
    "dog": ("canines", "a brown dog outdoors"),
    "dogs-jump": ("canines", "a dog outdoors"),
    "drift-chicane": ("cars", "a car drifting on asphalt"),
    "drift-straight": ("cars", "a car speeding with smoke"),
    "goat": ("hoofed_animals", "a goat on rocks"),
    "gold-fish": ("aquatic_animals", "goldfish swimming in water"),
    "horsejump-high": ("hoofed_animals", "a horse jumping"),
    "india": ("human_motion", "people in colorful traditional clothing"),
    "judo": ("human_motion", "two people wrestling on a mat"),
    "kite-surf": ("air_water_sports", "a person surfing on water"),
    "lab-coat": ("human_activity", "a person in a white coat indoors"),
    "libby": ("canines", "a small dog running outdoors"),
    "loading": ("human_activity", "people near a vehicle"),
    "mbike-trick": ("two_wheelers", "a motorcycle on a road"),
    "motocross-jump": ("two_wheelers", "a dirt bike jumping"),
    "paragliding-launch": ("air_water_sports", "a person with a parachute on a hill"),
    "parkour": ("human_motion", "a person jumping over concrete walls"),
    "pigs": ("hoofed_animals", "pigs walking outdoors"),
    "scooter-black": ("two_wheelers", "a person riding a scooter"),
    "shooting": ("human_activity", "a person holding a rifle"),
    "soapbox": ("cars", "people racing a soapbox cart"),
}


def _sample_sequence_frames(seq_dir: Path, num_frames: int = 6) -> list[np.ndarray]:
    img_files = sorted(seq_dir.glob("*.jpg"))
    if not img_files:
        raise FileNotFoundError(f"No JPG frames found under {seq_dir}")
    n = len(img_files)
    if num_frames == 1:
        indices = [n // 2]
    elif n <= num_frames:
        indices = list(range(n))
    else:
        indices = sorted({int(round(i * (n - 1) / (num_frames - 1))) for i in range(num_frames)})
    frames: list[np.ndarray] = []
    for idx in indices:
        img = cv2.imread(str(img_files[idx]))
        if img is None:
            raise RuntimeError(f"Failed to read {img_files[idx]}")
        frames.append(img)
    return frames


def _build_split_queries(
    sequences: list[str],
    *,
    split_name: str,
) -> list[dict[str, Any]]:
    """Build 1 positive + 2 disjoint-super-group hard negatives per sequence."""
    ordered = sorted(sequences)
    items: list[dict[str, Any]] = []
    for pos_idx, seq in enumerate(ordered):
        group, pos_text = _SEQUENCE_CATALOG[seq]
        items.append(
            {
                "event_id": f"{split_name}:{seq}:q0",
                "seq": seq,
                "query_idx": 0,
                "question": pos_text,
                "ground_truth": True,
            }
        )
        # Symmetric human/vehicle super-group exclusions to prevent any label overlap.
        excluded = {group}
        human_related = {"human_motion", "human_activity", "air_water_sports", "two_wheelers"}
        if group in human_related:
            excluded.update(human_related)
        if seq == "soapbox":
            excluded.update(human_related)
        if group == "human_activity":
            excluded.add(
                "cars"
            )  # Avoid matching loading ("people near a vehicle") onto soapbox/cars.
        neg_candidates = [
            other
            for other in sorted(_SEQUENCE_CATALOG)
            if _SEQUENCE_CATALOG[other][0] not in excluded
        ]
        for neg_offset in range(2):
            neg_seq = neg_candidates[(pos_idx * 3 + neg_offset * 5) % len(neg_candidates)]
            items.append(
                {
                    "event_id": f"{split_name}:{seq}:q{neg_offset + 1}",
                    "seq": seq,
                    "query_idx": neg_offset + 1,
                    "question": _SEQUENCE_CATALOG[neg_seq][1],
                    "ground_truth": False,
                }
            )
    return items


def _metrics_dict(m: EventEvalMetrics) -> dict[str, Any]:
    return {
        "tp": m.tp,
        "fp": m.fp,
        "tn": m.tn,
        "fn": m.fn,
        "precision": round(m.precision, 4),
        "recall": round(m.recall, 4),
        "event_f1": round(m.event_f1, 4),
        "false_alarm_rate": round(m.false_alarm_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run M4 SmolVLM2 + Distillation RTX 5060 ablation."
    )
    parser.add_argument("--davis-root", type=Path, default=Path("data/raw/davis2017/DAVIS"))
    parser.add_argument("--frames-per-clip", type=int, default=4)
    args = parser.parse_args()

    val_txt = args.davis_root / "ImageSets" / "2017" / "val.txt"
    all_sequences = sorted(
        line.strip() for line in val_txt.read_text().splitlines() if line.strip()
    )
    if len(all_sequences) != 30:
        raise RuntimeError(f"Expected 30 DAVIS-2017 val sequences, got {len(all_sequences)}")

    train_seqs = [s for i, s in enumerate(all_sequences) if i % 2 == 0]
    eval_seqs = [s for i, s in enumerate(all_sequences) if i % 2 == 1]

    seq_frames: dict[str, list[np.ndarray]] = {
        seq: _sample_sequence_frames(
            args.davis_root / "JPEGImages" / "480p" / seq, args.frames_per_clip
        )
        for seq in all_sequences
    }
    train_items = _build_split_queries(train_seqs, split_name="train")
    eval_items = _build_split_queries(eval_seqs, split_name="eval")

    probe = NvmlGpuProbe(device_index=0)
    # 3500 MiB governor ceiling ensures SAM2 (1600) + SmolVLM2 (2200) = 3800 forces mask shed.
    governor = VramBudgetGovernor(VramBudgetConfig(hard_ceiling_mb=3500), probe=probe)
    siglip2 = Siglip2Encoder(governor=governor)
    sam2 = Sam2VideoTrackerAdapter(governor=governor)
    vlm = SmolVLM2Adapter(
        governor=governor,
        response_format="vqa_yesno",
        max_frames=args.frames_per_clip,
        max_image_size=384,
        max_new_tokens=16,
    )

    baseline_external_nvml_mb = probe.used_vram_mb()
    peak_nvml_mb = baseline_external_nvml_mb
    peak_siglip_nvml_mb = baseline_external_nvml_mb
    peak_siglip_torch_mb = 0.0
    peak_vlm_torch_mb = 0.0

    # Step 1: Hot-path SigLIP 2 encoding on GPU (read logit_scale/bias AFTER weights load).
    seq_embs: dict[str, np.ndarray] = {}
    t_siglip_start = time.perf_counter()
    for seq, frames in seq_frames.items():
        seq_embs[seq] = siglip2.encode_crops(frames)
        now_nvml = probe.used_vram_mb()
        peak_siglip_nvml_mb = max(peak_siglip_nvml_mb, now_nvml)
        peak_nvml_mb = max(peak_nvml_mb, now_nvml)
        if siglip2.last_peak_vram_mb is not None:
            peak_siglip_torch_mb = max(peak_siglip_torch_mb, siglip2.last_peak_vram_mb)

    unique_questions = sorted({item["question"] for item in (train_items + eval_items)})
    q_mat = siglip2.encode_text(unique_questions)
    q_emb_map = {q: q_mat[i] for i, q in enumerate(unique_questions)}
    siglip_encode_ms_per_clip = (
        (time.perf_counter() - t_siglip_start) * 1000.0 / float(len(seq_frames))
    )
    logit_scale = siglip2.logit_scale
    logit_bias = siglip2.logit_bias
    siglip2.unload()
    governor.evict_tier("hot")

    # Step 2: Activate SAM 2.1 ("mask", 1600) then verify VLM burst (2200) sheds "mask".
    first_frame = seq_frames[train_seqs[0]][0]
    _ = sam2.start_session(
        "m4-shed-soak",
        first_frame,
        {1: BoxPromptSpec(xyxy=(20.0, 20.0, 120.0, 120.0), label="target")},
        frame_idx=0,
        ts_ms=0,
    )
    sam2_loaded_before_vlm = sam2.is_loaded
    mask_resident_before_vlm = governor.resident_mb_for("mask")
    peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())

    # Step 3: Run AsyncVlmWorker + SQLite WAL store over train + held-out eval clips.
    train_samples: list[DistillationSample] = []
    eval_teacher_preds: list[bool] = []
    eval_teacher_parse_failures = 0
    eval_teacher_runtime_errors = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        index = SemanticVideoIndex(
            Path(tmp_dir) / "m4_ablation.db",
            embedding_dim=768,
            siglip_logit_scale=logit_scale,
            siglip_logit_bias=logit_bias,
            gallery_backend="python",
        )
        worker = AsyncVlmWorker(vlm, index=index, max_queue_size=16)
        worker.start()
        try:

            def _run_batch(
                items: list[dict[str, Any]],
            ) -> list[tuple[dict[str, Any], VlmVerificationOutput, str | None]]:
                nonlocal peak_nvml_mb, peak_vlm_torch_mb
                results: list[tuple[dict[str, Any], VlmVerificationOutput, str | None]] = []
                # Submit in chunks <= max_queue_size so queue never drops benchmark items.
                for chunk_start in range(0, len(items), 8):
                    chunk = items[chunk_start : chunk_start + 8]
                    futs: list[tuple[dict[str, Any], Future[VlmVerificationOutput]]] = [
                        (it, worker.submit(it["event_id"], seq_frames[it["seq"]], it["question"]))
                        for it in chunk
                    ]
                    for it, fut in futs:
                        err_kind: str | None = None
                        try:
                            out = fut.result(timeout=120.0)
                        except AppError as exc:
                            err_kind = "parse" if exc.code_str == "CV_VLM_003" else "runtime"
                            out = VlmVerificationOutput(
                                event_id=it["event_id"],
                                verified=False,
                                confidence=0.5,
                                reasoning=f"Fallback after {exc.code_str}: {str(exc)[:100]}",
                            )
                        except Exception as exc:
                            err_kind = "runtime"
                            out = VlmVerificationOutput(
                                event_id=it["event_id"],
                                verified=False,
                                confidence=0.5,
                                reasoning=f"Fallback after runtime error: {str(exc)[:100]}",
                            )
                        peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
                        if vlm.last_peak_vram_mb is not None:
                            peak_vlm_torch_mb = max(peak_vlm_torch_mb, vlm.last_peak_vram_mb)
                        results.append((it, out, err_kind))
                return results

            train_res = _run_batch(train_items)
            sam2_loaded_during_vlm = sam2.is_loaded
            mask_resident_during_vlm = governor.resident_mb_for("mask")

            eval_res = _run_batch(eval_items)
        finally:
            worker.stop(timeout_sec=10.0)
            vlm_db_rows = index.vlm_verification_count()
            index.close()

        worker_mean_latency_ms = worker.mean_latency_ms
        worker_completed = worker.completed_count
        worker_failed = worker.failed_count

    if worker_completed == 0:
        raise RuntimeError(
            f"All {worker_failed} AsyncVlmWorker tasks failed; inspect VRAM/runtime errors"
        )

    for it, out, _err_kind in train_res:
        train_samples.append(
            DistillationSample(
                event_id=it["event_id"],
                frame_embs=seq_embs[it["seq"]],
                query_emb=q_emb_map[it["question"]],
                teacher_output=out,
            )
        )
    for _it, out, err_kind in eval_res:
        if err_kind == "parse":
            eval_teacher_parse_failures += 1
        elif err_kind == "runtime":
            eval_teacher_runtime_errors += 1
        eval_teacher_preds.append(bool(out.verified))

    active_vlm_quant = vlm.active_quantization
    vlm.unload()
    siglip2.unload()
    sam2.unload()
    for tier in ("vlm", "mask", "hot"):
        governor.evict_tier(tier)

    # Step 4: Baseline (SigLIP 2 Calibrated Threshold Only) tuned on train split.
    def _clip_cal_score(seq: str, question: str) -> float:
        sims = seq_embs[seq] @ q_emb_map[question]
        return calibrated_sigmoid_score(
            float(np.mean(sims)),
            logit_scale=logit_scale,
            logit_bias=logit_bias,
        )

    train_gt = [bool(it["ground_truth"]) for it in train_items]
    eval_gt = [bool(it["ground_truth"]) for it in eval_items]
    train_base_scores = [_clip_cal_score(it["seq"], it["question"]) for it in train_items]

    best_base_thr = 0.5
    best_base_f1 = -1.0
    for step in range(37):
        thr = 0.05 + step * 0.025
        m = compute_event_metrics(train_gt, [s >= thr for s in train_base_scores])
        if m.event_f1 > best_base_f1 or (
            math.isclose(m.event_f1, best_base_f1) and abs(thr - 0.5) < abs(best_base_thr - 0.5)
        ):
            best_base_f1 = m.event_f1
            best_base_thr = thr

    t_base_eval = time.perf_counter()
    eval_base_preds = [
        _clip_cal_score(it["seq"], it["question"]) >= best_base_thr for it in eval_items
    ]
    base_eval_ms_per_clip = (time.perf_counter() - t_base_eval) * 1000.0 / float(len(eval_items))
    baseline_metrics = compute_event_metrics(eval_gt, eval_base_preds)

    # Step 5: Distilled Student trained purely on SmolVLM2 soft pseudo-labels on train split.
    trainer = DistillationTrainer(
        l2_reg=1e-2,
        temperature=1.0,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
    )
    student = trainer.fit(train_samples)
    with tempfile.TemporaryDirectory() as tmp_model_dir:
        student_path = Path(tmp_model_dir) / "student.json"
        student.save(student_path)
        loaded_student = DistilledEventStudent.load(student_path)

    t_stu_eval = time.perf_counter()
    eval_stu_preds = [
        loaded_student.predict(seq_embs[it["seq"]], q_emb_map[it["question"]]) for it in eval_items
    ]
    student_eval_ms_per_clip = (time.perf_counter() - t_stu_eval) * 1000.0 / float(len(eval_items))

    teacher_metrics = compute_event_metrics(eval_gt, eval_teacher_preds)
    student_metrics = compute_event_metrics(eval_gt, eval_stu_preds)

    report: dict[str, Any] = {
        "dataset": (
            "DAVIS-2017 val event verification split "
            "(15 train / 15 held-out eval sequences, 45 clips each)"
        ),
        "hardware": {
            "gpu_total_vram_mb": probe.total_vram_mb(),
            "hard_ceiling_mb": 6656,
        },
        "vram_governor_soak": {
            "governor_soak_ceiling_mb": 3500,
            "sam2_loaded_before_vlm": sam2_loaded_before_vlm,
            "mask_resident_mb_before_vlm": mask_resident_before_vlm,
            "sam2_loaded_during_vlm": sam2_loaded_during_vlm,
            "mask_resident_mb_during_vlm": mask_resident_during_vlm,
            "peak_siglip_torch_mb": round(peak_siglip_torch_mb, 1),
            "peak_siglip_nvml_mb": int(peak_siglip_nvml_mb),
            "peak_vlm_torch_mb": round(peak_vlm_torch_mb, 1),
            "baseline_external_nvml_mb": int(baseline_external_nvml_mb),
            "peak_nvml_vram_mb": int(peak_nvml_mb),
            "peak_delta_nvml_mb": int(peak_nvml_mb) - int(baseline_external_nvml_mb),
            "within_managed_ceiling": peak_vlm_torch_mb <= 6656.0,
            "within_physical_ceiling": int(peak_nvml_mb) <= 7639,
            "within_hard_ceiling_nvml": int(peak_nvml_mb) <= 6656,
        },
        "siglip2_calibration": {
            "logit_scale": round(logit_scale, 4),
            "logit_bias": round(logit_bias, 4),
            "encode_ms_per_clip": round(siglip_encode_ms_per_clip, 3),
        },
        "ablation_eval_45_clips": {
            "baseline_siglip2_threshold": {
                "runtime": "CPU score over SigLIP2 BF16 clip embeddings",
                "threshold": round(best_base_thr, 4),
                "mean_verify_latency_ms": round(base_eval_ms_per_clip, 4),
                "peak_torch_vram_mb": round(peak_siglip_torch_mb, 1),
                "peak_nvml_vram_mb": int(peak_siglip_nvml_mb),
                **_metrics_dict(baseline_metrics),
            },
            "async_smolvlm2_teacher": {
                "model_id": vlm.model_id,
                "quantization": active_vlm_quant,
                "mean_verify_latency_ms": round(worker_mean_latency_ms, 2),
                "worker_completed": worker_completed,
                "worker_failed": worker_failed,
                "eval_parse_failures": eval_teacher_parse_failures,
                "eval_runtime_errors": eval_teacher_runtime_errors,
                "sqlite_vlm_rows": vlm_db_rows,
                "peak_torch_vram_mb": round(peak_vlm_torch_mb, 1),
                "peak_nvml_vram_mb": int(peak_nvml_mb),
                **_metrics_dict(teacher_metrics),
            },
            "distilled_student_cpu": {
                "runtime": "CPU logistic student (0 MiB extra VRAM)",
                "threshold": round(loaded_student.threshold, 4),
                "mean_verify_latency_ms": round(student_eval_ms_per_clip, 4),
                "peak_extra_vram_mb": 0,
                **_metrics_dict(student_metrics),
            },
        },
    }

    out_path = Path("docs/benchmarks/m4_vlm_distillation_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
