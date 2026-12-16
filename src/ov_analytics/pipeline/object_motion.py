"""Object-motion compensation for detections that arrive frames after they were computed."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

_Box = tuple[float, float, float, float]
_Projected = tuple[int, _Box, float, str]


def _to_working_gray(frame_bgr: np.ndarray, scale: float) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.asarray(gray)


def _prior_shift(source: _Box, prior: _Box, frame_wh: tuple[int, int]) -> np.ndarray:
    """Translation from `source` to `prior`, read off the box edges that were not clipped."""
    shift = np.zeros(2, dtype=np.float32)
    for axis in (0, 1):
        deltas = []
        if source[axis] > 0.5 and prior[axis] > 0.5:
            deltas.append(prior[axis] - source[axis])
        limit = frame_wh[axis] - 0.5
        if source[axis + 2] < limit and prior[axis + 2] < limit:
            deltas.append(prior[axis + 2] - source[axis + 2])
        if deltas:
            shift[axis] = float(np.mean(deltas))
    return shift


def _sample_points(gray: np.ndarray, box: np.ndarray, max_points: int) -> np.ndarray:
    """Corners inside the central part of `box`, where pixels most likely belong to the object."""
    h, w = gray.shape
    margin = 0.15 * (box[2:] - box[:2])
    x1, y1 = np.floor(np.maximum(box[:2] + margin, 0)).astype(int)
    x2, y2 = np.ceil(np.minimum(box[2:] - margin, (w, h))).astype(int)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.empty((0, 2), dtype=np.float32)
    corners: Any = cv2.goodFeaturesToTrack(
        gray[y1:y2, x1:x2], maxCorners=max_points, qualityLevel=0.01, minDistance=3
    )
    if corners is None:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(corners.reshape(-1, 2) + (x1, y1), dtype=np.float32)


def _template_shift(
    source_gray: np.ndarray, current_gray: np.ndarray, box: np.ndarray, prior: np.ndarray
) -> np.ndarray:
    """Coarse displacement of the box content, searched around the camera-motion estimate.

    Pyramidal LK alone locks onto a static background once an object has moved more than a
    fraction of its size, because its coarse levels are dominated by pixels outside the box.
    Falls back to `prior` when the patch is too small or has no convincing match.
    """
    h, w = source_gray.shape
    margin = 0.15 * (box[2:] - box[:2])
    x1, y1 = np.floor(np.maximum(box[:2] + margin, 0)).astype(int)
    x2, y2 = np.ceil(np.minimum(box[2:] - margin, (w, h))).astype(int)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return prior
    radius = int(min(96.0, 0.75 * max(x2 - x1, y2 - y1)))
    sx1, sy1 = (int(v) for v in np.maximum(np.rint(prior) + (x1, y1) - radius, 0))
    sx2, sy2 = (int(v) for v in np.minimum(np.rint(prior) + (x2, y2) + radius, (w, h)))
    if sx2 - sx1 < x2 - x1 or sy2 - sy1 < y2 - y1:
        return prior
    patch = source_gray[y1:y2, x1:x2]
    if float(patch.std()) < 2.0:
        return prior
    scores = cv2.matchTemplate(current_gray[sy1:sy2, sx1:sx2], patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, location = cv2.minMaxLoc(scores)
    if not np.isfinite(best) or best < 0.4:
        return prior
    return np.array([sx1 + location[0] - x1, sy1 + location[1] - y1], dtype=np.float32)


def _median_flow(
    source_gray: np.ndarray,
    current_gray: np.ndarray,
    points: np.ndarray,
    guess: np.ndarray,
    *,
    min_points: int,
    max_fb_error_px: float,
) -> np.ndarray | None:
    """Median displacement of the points that survive a forward-backward LK check."""
    if len(points) < min_points:
        return None
    lk: dict[str, Any] = {
        # The guess is already coarse-accurate; deeper pyramid levels would mix in background.
        "winSize": (15, 15),
        "maxLevel": 1,
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
    }
    p0 = points.reshape(-1, 1, 2)
    forward: Any = cv2.calcOpticalFlowPyrLK(source_gray, current_gray, p0, p0 + guess, **lk)
    p1, ok_fwd, _ = forward
    if p1 is None:
        return None
    backward: Any = cv2.calcOpticalFlowPyrLK(current_gray, source_gray, p1, p1 - guess, **lk)
    back, ok_bwd, _ = backward
    if back is None:
        return None
    fb_error = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
    keep = (ok_fwd.reshape(-1) == 1) & (ok_bwd.reshape(-1) == 1) & (fb_error <= max_fb_error_px)
    if int(keep.sum()) < max(min_points, int(np.ceil(0.3 * len(points)))):
        return None
    return np.asarray(np.median((p1 - p0).reshape(-1, 2)[keep], axis=0))


def compensate_object_motion(
    source_bgr: np.ndarray,
    current_bgr: np.ndarray,
    detections: Sequence[Any],
    projected: Sequence[_Projected],
    *,
    max_width: int = 480,
    max_points: int = 48,
    min_points: int = 6,
    max_fb_error_px: float = 1.0,
) -> list[_Projected]:
    """Move each projected detection box by the optical flow measured inside it.

    `detections` are in `source_bgr` coordinates and `projected` holds the camera-motion estimate
    `(source_index, box, conf, label)` of the same detections in `current_bgr`. A box whose flow
    passes the forward-backward check is the source box translated by the median flow; any other
    box keeps its camera-motion estimate.
    """
    if not projected or source_bgr.shape != current_bgr.shape:
        return list(projected)
    height, width = current_bgr.shape[:2]
    scale = min(1.0, max_width / float(width))
    source_gray = _to_working_gray(source_bgr, scale)
    current_gray = _to_working_gray(current_bgr, scale)

    out: list[_Projected] = []
    for src_idx, prior, conf, label in projected:
        source = tuple(float(v) for v in detections[src_idx].xyxy)
        source_box = (source[0], source[1], source[2], source[3])
        working_box = np.asarray(source_box) * scale
        camera_shift = _prior_shift(source_box, prior, (width, height)) * scale
        flow = _median_flow(
            source_gray,
            current_gray,
            _sample_points(source_gray, working_box, max_points),
            _template_shift(source_gray, current_gray, working_box, camera_shift),
            min_points=min_points,
            max_fb_error_px=max_fb_error_px,
        )
        box = prior
        if flow is not None:
            dx, dy = float(flow[0]) / scale, float(flow[1]) / scale
            x1 = max(0.0, min(width - 1.0, source_box[0] + dx))
            y1 = max(0.0, min(height - 1.0, source_box[1] + dy))
            x2 = max(0.0, min(float(width), source_box[2] + dx))
            y2 = max(0.0, min(float(height), source_box[3] + dy))
            if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
                box = (x1, y1, x2, y2)
        out.append((src_idx, box, conf, label))
    return out


__all__ = ["compensate_object_motion"]
