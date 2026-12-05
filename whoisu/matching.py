"""Similarity links between detections of the same family."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2

from .detection import Detection


@dataclass(frozen=True)
class SimilarityLink:
    first: int
    second: int
    distance: float
    score: float


def compare_objects(
    detections: list[Detection], threshold: float = 0.22
) -> list[SimilarityLink]:
    """Connect only members of the same family using Hu-moment shape distance.

    For the YOLO backend, each detection contour represents its bounding-box
    silhouette, so links also reflect broadly similar object proportions.
    Scores are visual indicators, not calibrated probabilities.
    """
    links: list[SimilarityLink] = []
    for first in range(len(detections)):
        for second in range(first + 1, len(detections)):
            a, b = detections[first], detections[second]
            if a.family != b.family:
                continue
            distance = float(
                cv2.matchShapes(a.contour, b.contour, cv2.CONTOURS_MATCH_I1, 0.0)
            )
            if math.isfinite(distance) and distance <= threshold:
                score = 100.0 * math.exp(-3.0 * distance)
                links.append(SimilarityLink(first, second, distance, score))
    return links
