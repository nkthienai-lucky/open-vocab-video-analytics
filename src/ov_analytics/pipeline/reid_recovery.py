"""Visual appearance Re-ID track recovery using normalized SigLIP 2 embeddings."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from cv_edge_sdk.tracking.types import TrackOutput
from scipy.optimize import linear_sum_assignment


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


def _warp_xyxy(
    xyxy: tuple[float, float, float, float],
    affine_warp: np.ndarray,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    corners = np.array(
        [
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ],
        dtype=np.float64,
    )
    warped = corners @ affine_warp.T
    nx1 = float(np.min(warped[:, 0]))
    ny1 = float(np.min(warped[:, 1]))
    nx2 = float(np.max(warped[:, 0]))
    ny2 = float(np.max(warped[:, 1]))
    if nx2 <= nx1:
        nx2 = nx1 + 1.0
    if ny2 <= ny1:
        ny2 = ny1 + 1.0
    return (nx1, ny1, nx2, ny2)


def _quality_weighted_alpha(
    base_alpha: float,
    conf: float,
    area: float,
    *,
    ref_area: float = 4096.0,
) -> float:
    q_conf = min(1.0, max(0.1, float(conf)))
    q_size = min(1.0, max(0.25, math.sqrt(max(1.0, area) / ref_area)))
    eff = base_alpha * (0.5 + q_conf * q_size)
    return min(0.85, max(0.05, eff))


def _update_class_votes(
    prev_votes: Mapping[int, float] | None,
    new_class_id: int,
    conf: float,
    dt: int,
    *,
    decay: float = 0.85,
) -> tuple[int, dict[int, float]]:
    factor = decay ** max(1, dt)
    votes: dict[int, float] = {k: v * factor for k, v in (prev_votes or {}).items()}
    votes[new_class_id] = votes.get(new_class_id, 0.0) + max(0.2, float(conf))
    dominant = max(votes.items(), key=lambda kv: (kv[1], kv[0] == new_class_id))[0]
    return dominant, votes


@dataclass(slots=True)
class TrackAppearanceEntry:
    """EMA appearance prototype and last spatiotemporal state for a canonical track ID."""

    canonical_id: int
    ema_embedding: np.ndarray
    last_xyxy: tuple[float, float, float, float]
    last_frame_idx: int
    class_id: int
    class_votes: dict[int, float] = field(default_factory=dict)
    velocity_xy: tuple[float, float] = (0.0, 0.0)


class AppearanceReIdLinker:
    """Hungarian visual Re-ID linker recovering canonical track IDs with CMC & class guards."""

    def __init__(
        self,
        *,
        cos_threshold: float = 0.78,
        max_gap_frames: int = 30,
        max_center_dist_ratio: float = 0.40,
        ema_alpha: float = 0.30,
        max_area_ratio: float = 3.0,
        max_lost_entries: int = 256,
        ambiguity_margin: float = 0.04,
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
        if (
            isinstance(max_lost_entries, bool)
            or not isinstance(max_lost_entries, int)
            or max_lost_entries < 1
        ):
            raise ValueError(f"max_lost_entries must be strict int >= 1, got {max_lost_entries!r}")
        if (
            isinstance(ambiguity_margin, bool)
            or not isinstance(ambiguity_margin, (int, float))
            or not math.isfinite(ambiguity_margin)
            or not (0.0 <= ambiguity_margin <= 1.0)
        ):
            raise ValueError(f"ambiguity_margin must be finite in [0, 1], got {ambiguity_margin!r}")

        self.cos_threshold = float(cos_threshold)
        self.max_gap_frames = int(max_gap_frames)
        self.max_center_dist_ratio = float(max_center_dist_ratio)
        self.ema_alpha = float(ema_alpha)
        self.max_area_ratio = float(max_area_ratio)
        self.max_lost_entries = int(max_lost_entries)
        self.ambiguity_margin = float(ambiguity_margin)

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

    def has_mapping(self, raw_track_id: int) -> bool:
        """Return True if raw_track_id already maps to a canonical ID."""
        return int(raw_track_id) in self._raw_to_canonical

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

    def warp_lost_boxes(self, affine_warp: np.ndarray | None) -> None:
        """Transform stored lost-track bounding boxes by per-frame camera motion affine matrix."""
        if affine_warp is None or not self._lost:
            return
        warp_arr = np.asarray(affine_warp, dtype=np.float64)
        if warp_arr.shape != (2, 3) or not np.isfinite(warp_arr).all():
            return
        for entry in self._lost.values():
            entry.last_xyxy = _warp_xyxy(entry.last_xyxy, warp_arr)
            vx, vy = entry.velocity_xy
            entry.velocity_xy = (
                float(warp_arr[0, 0] * vx + warp_arr[0, 1] * vy),
                float(warp_arr[1, 0] * vx + warp_arr[1, 1] * vy),
            )

    def resolve_and_update(
        self,
        tracks: Sequence[TrackOutput],
        embeddings: np.ndarray,
        *,
        frame_idx: int,
        frame_wh: tuple[int, int],
        live_raw_ids: Sequence[int] = (),
        unencoded_active_tracks: Sequence[TrackOutput] = (),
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
        live_cids: set[int] = {self.canonical_id_for(int(rid)) for rid in live_raw_ids}
        seen_cids: set[int] = set()
        unknown_indices: list[int] = []
        norm_embs: list[np.ndarray] = []

        new_active: dict[int, TrackAppearanceEntry] = {}

        # Refresh known tracks whose encoding was skipped via cooldown so they stay active.
        for trk in unencoded_active_tracks:
            raw_id = int(trk.track_id)
            self._max_seen_id = max(self._max_seen_id, raw_id)
            mapped = self._raw_to_canonical.get(raw_id)
            if mapped is None or mapped in seen_cids:
                continue
            prev = self._active.get(mapped)
            if prev is None:
                prev = self._lost.pop(mapped, None)
            if prev is None:
                continue
            cx_u, cy_u, _ = _box_center_and_area(trk.xyxy)
            pcx, pcy, _ = _box_center_and_area(prev.last_xyxy)
            dt_u = max(1, frame_idx - prev.last_frame_idx)
            vx_u = 0.5 * prev.velocity_xy[0] + 0.5 * ((cx_u - pcx) / float(dt_u))
            vy_u = 0.5 * prev.velocity_xy[1] + 0.5 * ((cy_u - pcy) / float(dt_u))
            new_active[mapped] = TrackAppearanceEntry(
                canonical_id=mapped,
                ema_embedding=prev.ema_embedding,
                last_xyxy=trk.xyxy,
                last_frame_idx=frame_idx,
                class_id=prev.class_id,
                class_votes=dict(prev.class_votes),
                velocity_xy=(vx_u, vy_u),
            )
            seen_cids.add(mapped)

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
            cx_k, cy_k, trk_area = _box_center_and_area(trk.xyxy)
            eff_alpha = _quality_weighted_alpha(self.ema_alpha, trk.conf, trk_area)
            if prev is not None and float(np.linalg.norm(norm_emb)) > 0.0:
                blended = _l2_normalize(
                    (1.0 - eff_alpha) * prev.ema_embedding + eff_alpha * norm_emb
                )
            elif prev is not None:
                blended = prev.ema_embedding
            else:
                blended = norm_emb

            dt_cls = frame_idx - prev.last_frame_idx if prev is not None else 1
            if prev is not None:
                pcx_k, pcy_k, _ = _box_center_and_area(prev.last_xyxy)
                dt_vel = max(1, dt_cls)
                vel_k = (
                    0.5 * prev.velocity_xy[0] + 0.5 * ((cx_k - pcx_k) / float(dt_vel)),
                    0.5 * prev.velocity_xy[1] + 0.5 * ((cy_k - pcy_k) / float(dt_vel)),
                )
            else:
                vel_k = (0.0, 0.0)
            dom_cls, next_votes = _update_class_votes(
                prev.class_votes if prev is not None else None,
                trk.class_id,
                trk.conf,
                dt_cls,
            )
            new_active[mapped] = TrackAppearanceEntry(
                canonical_id=mapped,
                ema_embedding=blended,
                last_xyxy=trk.xyxy,
                last_frame_idx=frame_idx,
                class_id=dom_cls,
                class_votes=next_votes,
                velocity_xy=vel_k,
            )
            seen_cids.add(mapped)

        # Move unseen active tracks to lost pool and evict expired lost entries (keep coasting).
        for cid, entry in list(self._active.items()):
            if cid not in new_active:
                self._lost[cid] = entry
        for cid in list(self._lost.keys()):
            if (
                cid not in live_cids
                and (frame_idx - self._lost[cid].last_frame_idx) > self.max_gap_frames
            ):
                self._lost.pop(cid, None)

        eligible_lost = [
            (lost_cid, lost_entry)
            for lost_cid, lost_entry in self._lost.items()
            if (
                lost_cid not in live_cids
                and lost_cid not in seen_cids
                and (frame_idx - lost_entry.last_frame_idx) <= self.max_gap_frames
                and float(np.linalg.norm(lost_entry.ema_embedding)) > 0.0
            )
        ]

        matched_unknown: dict[int, int] = {}
        if unknown_indices and eligible_lost:
            num_u = len(unknown_indices)
            num_l = len(eligible_lost)
            cost_mat = np.full((num_u, num_l), 1e6, dtype=np.float64)
            sim_mat = np.full((num_u, num_l), -1.0, dtype=np.float64)
            valid_mat = np.zeros((num_u, num_l), dtype=bool)

            for u_pos, idx in enumerate(unknown_indices):
                trk = tracks[idx]
                emb = norm_embs[idx]
                if float(np.linalg.norm(emb)) <= 0.0:
                    continue
                cx, cy, area = _box_center_and_area(trk.xyxy)
                for l_pos, (_lost_cid, lost_entry) in enumerate(eligible_lost):
                    gap = max(1, frame_idx - lost_entry.last_frame_idx)
                    max_dist_px = min(
                        self.max_center_dist_ratio * diag,
                        (0.10 + 0.05 * gap) * diag,
                    )
                    lx, ly, larea = _box_center_and_area(lost_entry.last_xyxy)
                    dt_proj = min(gap, 10)
                    px = lx + lost_entry.velocity_xy[0] * float(dt_proj)
                    py = ly + lost_entry.velocity_xy[1] * float(dt_proj)
                    spatial_dist = min(math.hypot(cx - lx, cy - ly), math.hypot(cx - px, cy - py))
                    if spatial_dist > max_dist_px:
                        continue
                    area_ratio = max(area, larea) / max(1.0, min(area, larea))
                    if area_ratio > self.max_area_ratio:
                        continue
                    cos_sim = float(np.dot(emb, lost_entry.ema_embedding))
                    req_cos = (
                        self.cos_threshold
                        if trk.class_id == lost_entry.class_id
                        else min(0.95, self.cos_threshold + 0.08)
                    )
                    if cos_sim >= req_cos:
                        sim_mat[u_pos, l_pos] = cos_sim
                        cost_mat[u_pos, l_pos] = -cos_sim
                        valid_mat[u_pos, l_pos] = True

            if bool(np.any(valid_mat)):
                row_ind, col_ind = linear_sum_assignment(cost_mat)
                for u_pos, l_pos in zip(row_ind, col_ind, strict=True):
                    if not valid_mat[u_pos, l_pos]:
                        continue
                    assigned_sim = float(sim_mat[u_pos, l_pos])
                    if self.ambiguity_margin > 0.0:
                        row_comp = [
                            float(sim_mat[u_pos, k])
                            for k in range(num_l)
                            if k != l_pos and valid_mat[u_pos, k]
                        ]
                        col_comp = [
                            float(sim_mat[r, l_pos])
                            for r in range(num_u)
                            if r != u_pos and valid_mat[r, l_pos]
                        ]
                        competitors = row_comp + col_comp
                        if (
                            competitors
                            and (assigned_sim - max(competitors)) < self.ambiguity_margin
                        ):
                            continue
                    matched_unknown[unknown_indices[u_pos]] = eligible_lost[l_pos][0]

        for idx in unknown_indices:
            trk = tracks[idx]
            raw_id = int(trk.track_id)
            norm_emb = norm_embs[idx]
            cx_n, cy_n, trk_area = _box_center_and_area(trk.xyxy)
            recovered_cid = matched_unknown.get(idx)
            if recovered_cid is not None:
                prev = self._lost.pop(recovered_cid)
                cid = recovered_cid
                eff_alpha = _quality_weighted_alpha(self.ema_alpha, trk.conf, trk_area)
                blended = _l2_normalize(
                    (1.0 - eff_alpha) * prev.ema_embedding + eff_alpha * norm_emb
                )
                dt_rec = max(1, frame_idx - prev.last_frame_idx)
                pcx_r, pcy_r, _ = _box_center_and_area(prev.last_xyxy)
                vel_n = (
                    0.5 * prev.velocity_xy[0] + 0.5 * ((cx_n - pcx_r) / float(dt_rec)),
                    0.5 * prev.velocity_xy[1] + 0.5 * ((cy_n - pcy_r) / float(dt_rec)),
                )
                dom_cls, next_votes = _update_class_votes(
                    prev.class_votes,
                    trk.class_id,
                    trk.conf,
                    dt_rec,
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
                vel_n = (0.0, 0.0)
                dom_cls, next_votes = _update_class_votes(None, trk.class_id, trk.conf, 1)
            self._raw_to_canonical[raw_id] = cid
            seen_cids.add(cid)
            new_active[cid] = TrackAppearanceEntry(
                canonical_id=cid,
                ema_embedding=blended,
                last_xyxy=trk.xyxy,
                last_frame_idx=frame_idx,
                class_id=dom_cls,
                class_votes=next_votes,
                velocity_xy=vel_n,
            )

        if len(self._lost) > self.max_lost_entries:
            evictable = sorted(
                (
                    (entry.last_frame_idx, cid)
                    for cid, entry in self._lost.items()
                    if cid not in live_cids
                ),
                key=lambda item: item[0],
            )
            excess = len(self._lost) - self.max_lost_entries
            for _ts, cid in evictable[:excess]:
                self._lost.pop(cid, None)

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
