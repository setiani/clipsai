"""
Motion-based region of interest (ROI) estimation for gameplay footage.

Fork change (see pipeline/CHANGELOG-vendor.md): live-stream gameplay often has
no useful face in the action area (the player character is seen from behind)
while a streamer facecam in a corner still trips MTCNN. This module estimates
the ROI from frame-to-frame motion instead, without any ML model.

Everything here is deterministic: fixed block grid, exhaustive window search,
median aggregation and a strict "first maximum wins" tie-break. No randomness.
"""

from __future__ import annotations

import cv2
import numpy as np

from .rect import Rect

BLOCK_SIZE = 16
DEFAULT_WORK_WIDTH = 320
DEFAULT_CENTER_PENALTY = 0.25
_EPS = 1e-9


def _as_gray(frame: np.ndarray) -> np.ndarray:
    """Return a 2-D float32 grayscale view of a frame (channel-order agnostic)."""
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D or 3-D frame, got shape {arr.shape}")
    return arr


def _downscale(gray: np.ndarray, work_width: int) -> tuple[np.ndarray, float]:
    """Downscale preserving aspect ratio; never upscale.

    Returns ``(scaled, scale)`` where ``scale = scaled_width / original_width``
    so original coordinates are recovered as ``x / scale``.
    """
    height, width = gray.shape
    if work_width <= 0 or width <= 0 or width <= work_width:
        return gray, 1.0
    scale = work_width / width
    scaled_height = max(1, int(round(height * scale)))
    scaled = cv2.resize(gray, (work_width, scaled_height), interpolation=cv2.INTER_AREA)
    return scaled, scale


def _block_energy(diff: np.ndarray, block: int = BLOCK_SIZE) -> np.ndarray:
    """Sum absolute difference per ``block``x``block`` cell (deterministic grid).

    Frames smaller than one block (after downscaling) are zero-padded so the
    grid always has at least one full cell instead of failing to reshape.
    """
    height, width = diff.shape
    if height < block or width < block:
        padded = np.zeros((max(height, block), max(width, block)), dtype=diff.dtype)
        padded[:height, :width] = diff
        diff = padded
        height, width = diff.shape
    rows = max(1, height // block)
    cols = max(1, width // block)
    trimmed = diff[: rows * block, : cols * block]
    return trimmed.reshape(rows, block, cols, block).sum(axis=(1, 3))


def motion_window(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    crop_width: int,
    crop_height: int,
    work_width: int = DEFAULT_WORK_WIDTH,
    center_penalty: float = DEFAULT_CENTER_PENALTY,
    edge_margin_frac: float = 0.0,
    tracking: bool = False,
) -> Rect:
    """Return the crop-sized ROI that follows motion between two frames.

    Steps (deterministic):
    1. downscale both grayscale frames to ``work_width``;
    2. absolute difference, summed per 16x16 block;
    3. subtract the per-frame median block energy (suppresses a global camera
       pan, which lights up every block equally);
    4. ignore blocks inside ``edge_margin_frac`` of each frame edge (HUD,
       facecam, borders);
    5. either slide a crop-wide window maximising energy minus the center
       penalty, or (``tracking``) center the crop on the dominant connected
       motion component;
    6. no motion at all -> the centered window.

    The returned :class:`Rect` is in ORIGINAL frame coordinates, with full
    frame height, so ``Resizer._calc_crop`` derives the correct y (centered for
    portrait sources, 0 for landscape).
    """
    prev = _as_gray(prev_gray)
    cur = _as_gray(cur_gray)
    if prev.shape != cur.shape:
        raise ValueError(f"frame shapes differ: {prev.shape} vs {cur.shape}")
    height, width = prev.shape
    if width <= 0 or height <= 0:
        raise ValueError("empty frame")

    prev_scaled, scale = _downscale(prev, work_width)
    cur_scaled, _ = _downscale(cur, work_width)
    scaled_height, scaled_width = prev_scaled.shape

    energy = _block_energy(np.abs(cur_scaled - prev_scaled))
    energy = np.clip(energy - np.median(energy), 0.0, None)

    margin_cols = min(
        energy.shape[1] // 2,
        max(0, int(round(edge_margin_frac * scaled_width / BLOCK_SIZE))),
    )
    # Vertical margin too: HUD bars and facecams also sit at the top/bottom
    # edge and would otherwise leak into the column sums.
    margin_rows = min(
        energy.shape[0] // 2,
        max(0, int(round(edge_margin_frac * scaled_height / BLOCK_SIZE))),
    )
    if margin_cols:
        energy[:, :margin_cols] = 0.0
        energy[:, energy.shape[1] - margin_cols :] = 0.0
    if margin_rows:
        energy[:margin_rows, :] = 0.0
        energy[energy.shape[0] - margin_rows :, :] = 0.0

    scaled_crop_w = min(scaled_width, max(1, int(round(crop_width * scale))))
    window_cols = min(energy.shape[1], max(1, int(round(scaled_crop_w / BLOCK_SIZE))))
    column_energy = energy.sum(axis=0)

    if column_energy.max() <= _EPS:
        x_scaled = (scaled_width - scaled_crop_w) // 2
        return _scaled_x_to_rect(x_scaled, scale, width, height, crop_width, crop_height)

    frame_max_start = max(0, len(column_energy) - window_cols)
    if 2 * margin_cols > frame_max_start:
        # Margins overlap (large edge_margin_frac on a narrow frame): no start
        # can respect both sides. Keep the window centred instead of pinning
        # it to the left margin, which would bias the crop to the right.
        min_start_index = max_start_index = frame_max_start // 2
    else:
        min_start_index = margin_cols
        max_start_index = frame_max_start - margin_cols

    if tracking:
        x_scaled = _dominant_motion_x(
            energy, scaled_crop_w, scaled_width, center_penalty
        )
        x_scaled = min(
            max(x_scaled, min_start_index * BLOCK_SIZE),
            max_start_index * BLOCK_SIZE,
        )
        return _scaled_x_to_rect(x_scaled, scale, width, height, crop_width, crop_height)

    candidates = range(min_start_index, max_start_index + 1)
    totals = [float(column_energy[i : i + window_cols].sum()) for i in candidates]
    best_total = max(totals) if totals else 0.0
    half_width = max(1.0, scaled_width / 2)

    best_x = min_start_index * BLOCK_SIZE
    best_score = float("-inf")
    for index, total in zip(candidates, totals, strict=False):
        x_scaled = index * BLOCK_SIZE
        center = x_scaled + scaled_crop_w / 2
        distance = abs(center - scaled_width / 2) / half_width  # 0 (center) .. 1
        score = total - center_penalty * best_total * distance
        if score > best_score:  # strict: first (smallest x) wins ties
            best_score = score
            best_x = x_scaled

    return _scaled_x_to_rect(best_x, scale, width, height, crop_width, crop_height)


def _dominant_motion_x(
    energy: np.ndarray,
    scaled_crop_w: int,
    scaled_width: int,
    center_penalty: float,
) -> int:
    """Crop x centred on the best connected motion component.

    Components are scored by energy minus the same center-distance penalty as
    the window search (``center_penalty * best_total * distance``), so
    ``VIAP_MOTION_CENTER_PENALTY`` also applies to tracking instead of always
    following the strongest (often edge) motion.
    """
    positive = energy[energy > 0]
    if positive.size == 0:
        return max(0, (scaled_width - scaled_crop_w) // 2)
    threshold = max(float(np.percentile(positive, 60)), float(energy.max()) * 0.25)
    mask = (energy >= threshold).astype(np.uint8)
    count, labels, _, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    totals = {label: float(energy[labels == label].sum()) for label in range(1, count)}
    if not totals:
        return max(0, (scaled_width - scaled_crop_w) // 2)
    best_total = max(totals.values())
    best_label = 0
    best_score = float("-inf")
    half_width = max(1.0, scaled_width / 2)
    for label, total in totals.items():
        centroid_x = float(centroids[label][0]) * BLOCK_SIZE + BLOCK_SIZE / 2
        distance = abs(centroid_x - scaled_width / 2) / half_width
        score = total - center_penalty * best_total * distance
        if score > best_score:
            best_score = score
            best_label = label

    if best_label == 0:
        return max(0, (scaled_width - scaled_crop_w) // 2)
    centroid_x = float(centroids[best_label][0]) * BLOCK_SIZE + BLOCK_SIZE / 2
    x = int(round(centroid_x - scaled_crop_w / 2))
    return min(max(0, x), max(0, scaled_width - scaled_crop_w))


def _scaled_x_to_rect(
    x_scaled: int,
    scale: float,
    width: int,
    height: int,
    crop_width: int,
    crop_height: int,
) -> Rect:
    """Map a scaled x back to original pixels and clamp it into the frame."""
    crop_w = min(max(1, crop_width), width)
    crop_h = min(max(1, crop_height), height)
    x = int(round(x_scaled / scale)) if scale > 0 else x_scaled
    x = min(max(0, x), max(0, width - crop_w))
    return Rect(x=x, y=max(0, (height - crop_h) // 2), width=crop_w, height=crop_h)


def aggregate_segment_x(xs: list[int], original_width: int, crop_width: int) -> int:
    """Median x across a segment's samples, clamped to the valid crop range."""
    max_x = max(0, original_width - crop_width)
    if not xs:
        return max_x // 2
    x = int(round(float(np.median(np.asarray(xs, dtype=np.float64)))))
    return min(max(0, x), max_x)


def smooth_segments(
    xs: list[int],
    max_shift_frac: float = 0.10,
    span: int | None = None,
) -> list[int]:
    """Limit the x shift between consecutive segments so the crop cannot jump.

    ``span`` is the maximum x range (``original_width - crop_width``); the
    allowed shift is ``max_shift_frac * span``. When omitted, the observed
    range of ``xs`` is used, so the call form ``smooth_segments(xs)`` still
    works with sensible defaults.
    """
    values = [int(x) for x in xs]
    if not values:
        return []
    if span is None:
        span = max(values) - min(values)
    span = max(0, int(span))
    max_shift = max(1, int(round(max_shift_frac * span))) if span > 0 else 0

    smoothed = [values[0]]
    for x in values[1:]:
        previous = smoothed[-1]
        x = min(max(x, previous - max_shift), previous + max_shift)
        smoothed.append(int(x))
    return smoothed
