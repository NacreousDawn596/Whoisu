"""Contour extraction for clean, high-contrast geometric shapes.

This backend is deliberately not a semantic detector. Use the optional YOLO
backend for photographs containing people, vehicles, signs, and other objects.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class Detection:
    contour: np.ndarray
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    area: float
    family: str
    object_id: int | None = None
    confidence: float | None = None


def _is_rectangle(approx: np.ndarray) -> bool:
    if len(approx) != 4:
        return False
    points = approx.reshape(4, 2).astype(np.float32)
    for index in range(4):
        a = points[(index - 1) % 4] - points[index]
        b = points[(index + 1) % 4] - points[index]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return False
        cosine = abs(float(np.dot(a, b))) / denom
        if cosine > 0.30:
            return False
    return True


def classify_shape(contour: np.ndarray) -> str:
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return "UNKNOWN"

    approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
    vertices = len(approx)
    area = max(float(cv2.contourArea(contour)), 1.0)
    circularity = 4.0 * math.pi * area / (perimeter * perimeter)
    hull_area = max(float(cv2.contourArea(cv2.convexHull(contour))), 1.0)
    solidity = area / hull_area

    if circularity >= 0.78 and vertices >= 6:
        return "CIRCLE"
    if vertices == 3:
        return "TRIANGLE"
    if _is_rectangle(approx):
        return "RECTANGLE"
    if vertices >= 8 and solidity < 0.82:
        return "STAR"
    if vertices == 5:
        return "PENTAGON"
    if vertices >= 7 and circularity >= 0.58:
        return "ELLIPSE"
    return "IRREGULAR"


def _intersection_over_union(a: tuple[int, int, int, int],
                             b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def extract_objects(
    frame: np.ndarray,
    min_area: float = 180.0,
    max_detections: int = 80,
    canny_low: int = 55,
    canny_high: int = 145,
) -> list[Detection]:
    """Find isolated geometric silhouettes without merging the whole scene.

    No morphological closing is applied: on photographs it tends to connect
    unrelated edges across billboards, wires, windows, and other textures.
    Border-touching and oversized contours are rejected explicitly.
    """
    if frame is None or frame.size == 0:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = frame.shape[:2]
    frame_area = float(width * height)
    candidates: list[Detection] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > frame_area * 0.12:
            continue

        x, y, box_width, box_height = cv2.boundingRect(contour)
        if box_width < 12 or box_height < 12:
            continue
        # A frame edge is not an object. Reject boxes touching the image border
        # and boxes that dominate either dimension (not only the whole frame).
        if x <= 1 or y <= 1 or x + box_width >= width - 1 or y + box_height >= height - 1:
            continue
        if box_width > width * 0.72 or box_height > height * 0.72:
            continue
        if max(box_width / box_height, box_height / box_width) > 8.0:
            continue

        extent = area / float(box_width * box_height)
        if extent < 0.08:
            continue

        moments = cv2.moments(contour)
        if moments["m00"]:
            center = (
                int(moments["m10"] / moments["m00"]),
                int(moments["m01"] / moments["m00"]),
            )
        else:
            center = (x + box_width // 2, y + box_height // 2)

        candidates.append(
            Detection(
                contour=contour,
                bbox=(x, y, box_width, box_height),
                center=center,
                area=area,
                family=classify_shape(contour),
            )
        )

    # Keep the strongest contour in each overlapping region.
    candidates.sort(key=lambda item: item.area, reverse=True)
    kept: list[Detection] = []
    for candidate in candidates:
        if any(_intersection_over_union(candidate.bbox, other.bbox) > 0.55
               for other in kept):
            continue
        kept.append(candidate)
        if len(kept) >= max_detections:
            break

    return sorted(kept, key=lambda item: (item.center[1], item.center[0]))
