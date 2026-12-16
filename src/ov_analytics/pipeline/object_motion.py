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


def _warp_points(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return np.asarray(points @ affine[:, :2].T + affine[:, 2], dtype=np.float32)


def _warp_box(box: _Box, affine: np.ndarray) -> _Box:
    """Axis-aligned bounds of `box` under `affine`, not clipped to any frame."""
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) @ affine[:, :2].T + affine[:, 2]
    low, high = corners.min(axis=0), corners.max(axis=0)
    return (float(low[0]), float(low[1]), float(high[0]), float(high[1]))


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
    predicted: np.ndarray,
    offset: np.ndarray,
    *,
    min_points: int,
    max_fb_error_px: float,
) -> np.ndarray | None:
    """Median flow left over after camera motion, over points passing a forward-backward check.

    `predicted` is where camera motion alone puts `points`; the search starts at
    `predicted + offset` and the result is the median of `tracked - predicted`.
    """
    if len(points) < min_points:
        return None
    lk: dict[str, Any] = {
        # The guess is already coarse-accurate; deeper pyramid levels would mix in background.
        "winSize": (15, 15),
        "maxLevel": 1,
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
    }
    p0 = points.reshape(-1, 1, 2)
    guess = (predicted - points + offset).reshape(-1, 1, 2).astype(np.float32)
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
    return np.asarray(np.median((p1.reshape(-1, 2) - predicted)[keep], axis=0))


def compensate_object_motion(
    source_bgr: np.ndarray,
    current_bgr: np.ndarray,
    detections: Sequence[Any],
    projected: Sequence[_Projected],
    camera_affine: np.ndarray,
    *,
    max_width: int = 480,
    max_points: int = 48,
    min_points: int = 6,
    max_fb_error_px: float = 1.0,
) -> list[_Projected]:
    """Add the object's own motion, measured by optical flow, to camera-compensated boxes.

    `detections` are in `source_bgr` coordinates, `camera_affine` is the 2x3 camera motion from
    `source_bgr` to `current_bgr`, and `projected` holds the resulting clipped estimate
    `(source_index, box, conf, label)` of each detection. A box whose flow passes the
    forward-backward check takes its size from the unclipped camera-warped box and is shifted by
    the median flow left over after camera motion; any other box keeps its camera estimate.
    """
    if not projected or source_bgr.shape != current_bgr.shape:
        return list(projected)
    height, width = current_bgr.shape[:2]
    scale = min(1.0, max_width / float(width))
    source_gray = _to_working_gray(source_bgr, scale)
    current_gray = _to_working_gray(current_bgr, scale)
    working_affine = np.array(camera_affine, dtype=np.float64)
    working_affine[:, 2] *= scale

    out: list[_Projected] = []
    for src_idx, prior, conf, label in projected:
        source = tuple(float(v) for v in detections[src_idx].xyxy)
        source_box = (source[0], source[1], source[2], source[3])
        working_box = np.asarray(source_box) * scale
        center = (0.5 * (working_box[:2] + working_box[2:]))[None, :]
        camera_shift = (_warp_points(center, working_affine) - center)[0]
        coarse = _template_shift(source_gray, current_gray, working_box, camera_shift)
        points = _sample_points(source_gray, working_box, max_points)
        flow = _median_flow(
            source_gray,
            current_gray,
            points,
            _warp_points(points, working_affine),
            coarse - camera_shift,
            min_points=min_points,
            max_fb_error_px=max_fb_error_px,
        )
        box = prior
        if flow is not None:
            dx, dy = float(flow[0]) / scale, float(flow[1]) / scale
            warped = _warp_box(source_box, camera_affine)
            x1 = max(0.0, min(width - 1.0, warped[0] + dx))
            y1 = max(0.0, min(height - 1.0, warped[1] + dy))
            x2 = max(0.0, min(float(width), warped[2] + dx))
            y2 = max(0.0, min(float(height), warped[3] + dy))
            if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
                box = (x1, y1, x2, y2)
        out.append((src_idx, box, conf, label))
    return out


__all__ = ["compensate_object_motion"]
