from __future__ import annotations

import cv2
import numpy as np

from utils.types import LaneInfo


def estimate_lane_center(mask: np.ndarray, min_pixels: int = 120) -> LaneInfo:
    """Estimate lane-center offset from a binary lane mask.

    Positive offset means the lane center is to the right of the frame center.
    """
    if mask is None or mask.size == 0:
        return LaneInfo(False, mask, None, 0.0, "lane unavailable")
    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape[:2]
    roi = binary[int(height * 0.55) :, :]
    ys, xs = np.where(roi > 0)
    if len(xs) < min_pixels:
        return LaneInfo(False, mask, None, float(binary.mean()), "lane not detected")

    frame_center = width / 2.0
    left_pixels = xs[xs < frame_center]
    right_pixels = xs[xs >= frame_center]
    if len(left_pixels) > min_pixels // 4 and len(right_pixels) > min_pixels // 4:
        lane_center = 0.5 * (float(np.median(left_pixels)) + float(np.median(right_pixels)))
    else:
        lane_center = float(np.median(xs))
    offset = lane_center - frame_center
    confidence = min(1.0, len(xs) / float(roi.size) * 18.0)
    return LaneInfo(True, mask, offset, confidence, "lane detected")


def classical_lane_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """OpenCV fallback for demos before the U-Net checkpoint is trained."""
    height, width = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 180), (180, 70, 255))
    yellow = cv2.inRange(hsv, (15, 60, 80), (40, 255, 255))
    mask = cv2.bitwise_or(white, yellow)
    roi = np.zeros_like(mask)
    polygon = np.array(
        [
            [
                (int(width * 0.08), height),
                (int(width * 0.42), int(height * 0.55)),
                (int(width * 0.58), int(height * 0.55)),
                (int(width * 0.92), height),
            ]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(roi, polygon, 255)
    mask = cv2.bitwise_and(mask, roi)
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

