"""Visual appearance Re-ID track recovery using normalized SigLIP 2 embeddings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from cv_edge_sdk.tracking.types import TrackOutput


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def _box_center_and_area(xyxy: tuple[float, float, float, float]) -> tuple[float, float, float]:
    x1, y1, x2, y2 = xyxy
    w = max(0.0, float(x2) - float(x1))
    h = max(0.0, float(y2) - float(y1))
    return float(x1) + 0.5 * w, float(y1) + 0.5 * h, max(1.0, w * h)


@dataclass(slots=True)
class TrackAppearanceEntry:
    """EMA appearance prototype and last spatiotemporal state for a canonical track ID."""

    canonical_id: int
    ema_embedding: np.ndarray
    last_xyxy: tuple[float, float, float, float]
    last_frame_idx: int
    class_id: int


class AppearanceReIdLinker:
    """BoT-SORT-style visual Re-ID linker recovering canonical track IDs after short losses."""

    def __init__(
        self,
        *,
        cos_threshold: float = 0.78,
        max_gap_frames: int = 30,
        max_center_dist_ratio: float = 0.40,
        ema_alpha: float = 0.30,
        max_area_ratio: float = 3.0,
    ) -> None:
        if (
            isinstance(cos_threshold, bool)
            or not isinstance(cos_threshold, (int, float))
            or not math.isfinite(cos_threshold)
            or not (0.0 <= cos_threshold <= 1.0)
        ):
            raise ValueError(f"cos_threshold must be finite in [0, 1], got {cos_threshold!r}")
        if (
            isinstance(max_gap_frames, bool)
            or not isinstance(max_gap_frames, int)
            or max_gap_frames < 1
        ):
            raise ValueError(f"max_gap_frames must be strict int >= 1, got {max_gap_frames!r}")
        if (
            isinstance(max_center_dist_ratio, bool)
            or not isinstance(max_center_dist_ratio, (int, float))
            or not math.isfinite(max_center_dist_ratio)
            or max_center_dist_ratio <= 0.0
        ):
            raise ValueError(
                f"max_center_dist_ratio must be finite > 0, got {max_center_dist_ratio!r}"
            )
        if (
            isinstance(ema_alpha, bool)
            or not isinstance(ema_alpha, (int, float))
            or not math.isfinite(ema_alpha)
            or not (0.0 < ema_alpha <= 1.0)
        ):
            raise ValueError(f"ema_alpha must be finite in (0, 1], got {ema_alpha!r}")
        if (
            isinstance(max_area_ratio, bool)
            or not isinstance(max_area_ratio, (int, float))
            or not math.isfinite(max_area_ratio)
            or max_area_ratio < 1.0
        ):
            raise ValueError(f"max_area_ratio must be finite >= 1.0, got {max_area_ratio!r}")

        self.cos_threshold = cos_threshold
        self.max_gap_frames = max_gap_frames
        self.max_center_dist_ratio = max_center_dist_ratio
        self.ema_alpha = ema_alpha
        self.max_area_ratio = max_area_ratio

        self._raw_to_canonical: dict[int, int] = {}
        self._active: dict[int, TrackAppearanceEntry] = {}
        self._lost: dict[int, TrackAppearanceEntry] = {}
        self._max_seen_id: int = 0

    def reset(self) -> None:
        """Clear all active, lost, and alias track mappings across scene cuts."""
        self._raw_to_canonical.clear()
        self._active.clear()
        self._lost.clear()
        self._max_seen_id = 0

    def canonical_id_for(self, raw_track_id: int) -> int:
        """Return canonical track_id for a raw tracker track_id (identity if unmapped)."""
        return self._raw_to_canonical.get(int(raw_track_id), int(raw_track_id))

    def remap_tracks(self, tracks: Sequence[TrackOutput]) -> list[TrackOutput]:
        """Apply active raw->canonical track ID mappings without changing embeddings."""
        remapped: list[TrackOutput] = []
        for trk in tracks:
            cid = self.canonical_id_for(trk.track_id)
            remapped.append(replace(trk, track_id=cid) if cid != trk.track_id else trk)
        return remapped

    def resolve_and_update(
        self,
        tracks: Sequence[TrackOutput],
        embeddings: np.ndarray,
        *,
        frame_idx: int,
        frame_wh: tuple[int, int],
        live_raw_ids: Sequence[int] = (),
    ) -> list[TrackOutput]:
        """Link newly spawned tracks to recently lost visual prototypes and update EMAs."""
        if len(tracks) > 0:
            emb_arr = np.asarray(embeddings, dtype=np.float32)
            if emb_arr.ndim != 2 or emb_arr.shape[0] != len(tracks):
                raise ValueError(
                    f"embeddings shape {emb_arr.shape} must be (N, D) matching N={len(tracks)}"
                )
        else:
            emb_arr = np.empty((0, 0), dtype=np.float32)

        diag = max(1.0, math.hypot(float(frame_wh[0]), float(frame_wh[1])))
        max_dist_px = self.max_center_dist_ratio * diag

        live_cids: set[int] = {self.canonical_id_for(int(rid)) for rid in live_raw_ids}
        seen_cids: set[int] = set()
        unknown_indices: list[int] = []
        norm_embs: list[np.ndarray] = []

        new_active: dict[int, TrackAppearanceEntry] = {}

        for idx, trk in enumerate(tracks):
            norm_emb = _l2_normalize(emb_arr[idx])
            norm_embs.append(norm_emb)
            raw_id = int(trk.track_id)
            self._max_seen_id = max(self._max_seen_id, raw_id)
            mapped = self._raw_to_canonical.get(raw_id)
            if mapped is None or mapped in seen_cids:
                unknown_indices.append(idx)
                continue

            prev = self._active.get(mapped)
            if prev is None:
                prev = self._lost.pop(mapped, None)
            if prev is not None and float(np.linalg.norm(norm_emb)) > 0.0:
                blended = _l2_normalize(
                    (1.0 - self.ema_alpha) * prev.ema_embedding + self.ema_alpha * norm_emb
                )
            elif prev is not None:
                blended = prev.ema_embedding
            else:
                blended = norm_emb

            new_active[mapped] = TrackAppearanceEntry(
                canonical_id=mapped,
                ema_embedding=blended,
                last_xyxy=trk.xyxy,
                last_frame_idx=frame_idx,
                class_id=trk.class_id,
            )
            seen_cids.add(mapped)

        # Move unseen active tracks to lost pool and evict expired lost tracks.
        for cid, entry in list(self._active.items()):
            if cid not in new_active:
                self._lost[cid] = entry
        for cid in list(self._lost.keys()):
            if (
                cid not in live_cids
                and (frame_idx - self._lost[cid].last_frame_idx) > self.max_gap_frames
            ):
                self._lost.pop(cid, None)

        # Build valid candidate recovery pairs between new tracks and eligible lost entries.
        candidates: list[tuple[float, int, int]] = []
        for idx in unknown_indices:
            trk = tracks[idx]
            emb = norm_embs[idx]
            if float(np.linalg.norm(emb)) <= 0.0:
                continue
            cx, cy, area = _box_center_and_area(trk.xyxy)
            for lost_cid, lost_entry in self._lost.items():
                if lost_cid in live_cids or lost_cid in seen_cids:
                    continue
                if (frame_idx - lost_entry.last_frame_idx) > self.max_gap_frames:
                    continue
                if float(np.linalg.norm(lost_entry.ema_embedding)) <= 0.0:
                    continue
                lx, ly, larea = _box_center_and_area(lost_entry.last_xyxy)
                if math.hypot(cx - lx, cy - ly) > max_dist_px:
                    continue
                area_ratio = max(area, larea) / max(1.0, min(area, larea))
                if area_ratio > self.max_area_ratio:
                    continue
                cos_sim = float(np.dot(emb, lost_entry.ema_embedding))
                if cos_sim >= self.cos_threshold:
                    candidates.append((cos_sim, idx, lost_cid))

        candidates.sort(key=lambda item: -item[0])
        matched_unknown: dict[int, int] = {}
        used_lost: set[int] = set()
        for _sim, idx, lost_cid in candidates:
            if idx in matched_unknown or lost_cid in used_lost:
                continue
            matched_unknown[idx] = lost_cid
            used_lost.add(lost_cid)

        for idx in unknown_indices:
            trk = tracks[idx]
            raw_id = int(trk.track_id)
            norm_emb = norm_embs[idx]
            recovered_cid = matched_unknown.get(idx)
            if recovered_cid is not None:
                prev = self._lost.pop(recovered_cid)
                cid = recovered_cid
                blended = _l2_normalize(
                    (1.0 - self.ema_alpha) * prev.ema_embedding + self.ema_alpha * norm_emb
                )
            else:
                if raw_id in live_cids or raw_id in seen_cids or raw_id in self._lost:
                    self._max_seen_id = (
                        max(self._max_seen_id, *live_cids, *seen_cids, *self._lost.keys()) + 1
                    )
                    cid = self._max_seen_id
                else:
                    cid = raw_id
                blended = norm_emb
            self._raw_to_canonical[raw_id] = cid
            seen_cids.add(cid)
            new_active[cid] = TrackAppearanceEntry(
                canonical_id=cid,
                ema_embedding=blended,
                last_xyxy=trk.xyxy,
                last_frame_idx=frame_idx,
                class_id=trk.class_id,
            )

        self._active = new_active
        kept_cids = set(self._active.keys()) | set(self._lost.keys()) | live_cids
        for raw_key, target_cid in list(self._raw_to_canonical.items()):
            if target_cid not in kept_cids:
                self._raw_to_canonical.pop(raw_key, None)

        return [
            replace(trk, track_id=self.canonical_id_for(trk.track_id))
            if self.canonical_id_for(trk.track_id) != trk.track_id
            else trk
            for trk in tracks
        ]
