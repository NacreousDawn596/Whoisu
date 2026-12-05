"""Contour extraction and lightweight geometric shape description."""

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

    approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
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


def extract_objects(
    frame: np.ndarray,
    min_area: float = 180.0,
    max_detections: int = 80,
    canny_low: int = 55,
    canny_high: int = 145,
) -> list[Detection]:
    """Find candidate silhouettes in a BGR frame.

    This intentionally uses classical edges rather than a pretrained semantic
    detector: it groups objects by contour shape, not by what they represent.
    """
    if frame is None or frame.size == 0:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = frame.shape[:2]
    frame_area = float(width * height)
    candidates: list[Detection] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > frame_area * 0.92:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 8 or h < 8 or (w >= width * 0.98 and h >= height * 0.98):
            continue
        moments = cv2.moments(contour)
        if moments["m00"]:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2

        candidates.append(
            Detection(
                contour=contour,
                bbox=(x, y, w, h),
                center=(cx, cy),
                area=area,
                family=classify_shape(contour),
            )
        )

    # Largest first; remove near-identical nested/duplicate boxes.
    candidates.sort(key=lambda item: item.area, reverse=True)
    kept: list[Detection] = []
    for candidate in candidates:
        x, y, w, h = candidate.bbox
        duplicate = False
        for other in kept:
            ox, oy, ow, oh = other.bbox
            ix1, iy1 = max(x, ox), max(y, oy)
            ix2, iy2 = min(x + w, ox + ow), min(y + h, oy + oh)
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            smaller = min(w * h, ow * oh)
            if smaller and intersection / smaller > 0.82:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
        if len(kept) >= max_detections:
            break

    return sorted(kept, key=lambda item: (item.center[1], item.center[0]))
