"""Pure-NumPy COCO-compatible binary mask RLE codec and DAVIS/SA-V J&F metrics."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from ov_analytics.errors import ov_error
from ov_analytics.schemas import MaskRLE


def _validate_binary_mask(mask: np.ndarray, *, name: str = "mask") -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ov_error(
            "CV_MASK_002",
            f"{name} must be a non-empty 2-D array, got shape {arr.shape}",
        )
    if arr.dtype != np.bool_:
        if not np.issubdtype(arr.dtype, np.number):
            raise ov_error(
                "CV_MASK_002",
                f"{name} must be numeric or boolean, got dtype {arr.dtype}",
            )
        if not np.isfinite(arr).all():
            raise ov_error("CV_MASK_002", f"{name} contains NaN or Inf")
    return np.asarray(arr != 0, dtype=np.uint8)


def encode_mask_rle(mask: np.ndarray) -> MaskRLE:
    """Encode a 2-D binary mask into COCO-compatible Fortran-order MaskRLE."""
    bin_mask = _validate_binary_mask(mask)
    h, w = int(bin_mask.shape[0]), int(bin_mask.shape[1])
    flat = np.asfortranarray(bin_mask).ravel(order="F")

    if flat.size == 0:
        raise ov_error("CV_MASK_002", "Cannot encode empty mask")

    # Find run boundaries in vectorized NumPy
    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [flat.size]))
    run_lengths = (ends - starts).tolist()

    if int(flat[0]) == 1:
        counts = tuple([0, *(int(c) for c in run_lengths)])
    else:
        counts = tuple(int(c) for c in run_lengths)

    return MaskRLE(size_hw=(h, w), counts=counts)


def decode_mask_rle(rle: MaskRLE) -> np.ndarray:
    """Decode COCO-compatible Fortran-order MaskRLE into uint8 (H, W) {0, 1} mask."""
    h, w = rle.size_hw
    total = h * w
    if sum(rle.counts) != total or any(c < 0 for c in rle.counts):
        raise ov_error(
            "CV_MASK_002",
            f"Invalid MaskRLE counts sum for shape {(h, w)}",
        )
    flat = np.empty(total, dtype=np.uint8)
    pos = 0
    val = 0
    for count in rle.counts:
        if count > 0:
            flat[pos : pos + count] = val
            pos += count
        val = 1 - val
    return np.reshape(flat, (h, w), order="F")


def _validate_pair(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred = _validate_binary_mask(pred_mask, name="pred_mask")
    gt = _validate_binary_mask(gt_mask, name="gt_mask")
    if pred.shape != gt.shape:
        raise ov_error(
            "CV_MASK_002",
            f"Mask shape mismatch: pred={pred.shape} vs gt={gt.shape}",
        )
    return pred, gt


def compute_jaccard_j(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute Jaccard index (IoU) between binary prediction and ground-truth masks."""
    pred, gt = _validate_pair(pred_mask, gt_mask)
    pred_b = pred > 0
    gt_b = gt > 0
    inter = int(np.count_nonzero(pred_b & gt_b))
    union = int(np.count_nonzero(pred_b | gt_b))
    if union == 0:
        return 1.0
    return float(inter / union)


def _extract_boundary(mask_bool: np.ndarray) -> np.ndarray:
    if not np.any(mask_bool):
        return np.zeros_like(mask_bool, dtype=bool)
    structure = np.ones((3, 3), dtype=bool)
    # border_value=0 ensures edge pixels of all-ones or 1x1 masks retain a boundary.
    eroded = binary_erosion(mask_bool, structure=structure, border_value=0)
    return np.asarray(mask_bool ^ eroded, dtype=bool)


def compute_contour_f(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    bound_th: float = 0.008,
) -> float:
    """Compute DAVIS/SA-V contour F-measure using boundary distance matching."""
    if (
        isinstance(bound_th, bool)
        or not isinstance(bound_th, (int, float))
        or not math.isfinite(bound_th)
        or bound_th < 0.0
    ):
        raise ValueError(f"bound_th must be finite >= 0, got {bound_th!r}")
    pred, gt = _validate_pair(pred_mask, gt_mask)
    pred_b = pred > 0
    gt_b = gt > 0

    pred_fg = _extract_boundary(pred_b)
    gt_fg = _extract_boundary(gt_b)

    n_pred = int(np.count_nonzero(pred_fg))
    n_gt = int(np.count_nonzero(gt_fg))
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    h, w = pred.shape
    bound_pix = max(1, int(math.ceil(bound_th * math.hypot(h, w)))) if bound_th > 0.0 else 0

    dist_to_gt = distance_transform_edt(~gt_fg)
    dist_to_pred = distance_transform_edt(~pred_fg)

    pred_match = int(np.count_nonzero(pred_fg & (dist_to_gt <= float(bound_pix))))
    gt_match = int(np.count_nonzero(gt_fg & (dist_to_pred <= float(bound_pix))))

    precision = pred_match / n_pred
    recall = gt_match / n_gt
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return float((2.0 * precision * recall) / denom)


def compute_j_and_f(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    bound_th: float = 0.008,
) -> tuple[float, float, float]:
    """Compute (J, F, (J + F) / 2) for binary segmentation masks."""
    j = compute_jaccard_j(pred_mask, gt_mask)
    f = compute_contour_f(pred_mask, gt_mask, bound_th=bound_th)
    return j, f, 0.5 * (j + f)
