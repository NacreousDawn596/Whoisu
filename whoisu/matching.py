"""Spatially restrained, box-based similarity links for scene detections."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .detection import Detection


@dataclass(frozen=True)
class SimilarityLink:
    first: int
    second: int
    distance: float
    score: float


def _aspect_distance(a: Detection, b: Detection) -> float:
    """Log-ratio distance between bounding-box aspect ratios."""
    _, _, aw, ah = a.bbox
    _, _, bw, bh = b.bbox
    aspect_a = max(aw / max(ah, 1), 1e-4)
    aspect_b = max(bw / max(bh, 1), 1e-4)
    return abs(math.log(aspect_a / aspect_b))


def _relative_distance(a: Detection, b: Detection) -> float:
    """Distance in characteristic object widths, independent of image size."""
    size_a = max(a.bbox[2], a.bbox[3])
    size_b = max(b.bbox[2], b.bbox[3])
    scale = max(float(size_a), float(size_b), 24.0)
    return math.dist(a.center, b.center) / scale


def compare_objects(
    detections: list[Detection],
    threshold: float = 0.22,
    max_size_multiple: float = 4.5,
    max_links_per_object: int = 1,
    excluded_families: tuple[str, ...] = ("PERSON",),
) -> list[SimilarityLink]:
    """Pair nearby, same-family objects with similar visual proportions.

    Open-vocabulary detections are rectangular boxes, not image contours, so
    comparing their synthetic rectangle contours with Hu moments is misleading.
    Instead, compare box aspect ratios and distance relative to object size.
    Keep only sparse nearest-neighbour pairs to avoid long, tangled lines.

    `threshold` is the maximum log-aspect-ratio distance (lower is stricter).
    `max_size_multiple` limits how many characteristic object widths can
    separate a pair. People are excluded by default because linking a crowd
    creates distracting lines; their count is summarized separately.
    """
    if len(detections) < 2:
        return []

    candidates: list[tuple[float, float, int, int]] = []
    for first, a in enumerate(detections):
        if a.family.upper() in excluded_families:
            continue
        for second in range(first + 1, len(detections)):
            b = detections[second]
            if a.family.upper() != b.family.upper():
                continue

            spatial_distance = _relative_distance(a, b)
            if spatial_distance > max_size_multiple:
                continue

            shape_distance = _aspect_distance(a, b)
            if shape_distance > threshold:
                continue

            # Similarity dominates; closeness is the tiebreaker.
            cost = shape_distance + spatial_distance * 0.018
            candidates.append((cost, spatial_distance, first, second))

    candidates.sort()
    degrees = [0] * len(detections)
    links: list[SimilarityLink] = []

    for cost, _, first, second in candidates:
        if (
            degrees[first] >= max_links_per_object
            or degrees[second] >= max_links_per_object
        ):
            continue
        score = 100.0 * math.exp(-cost)
        links.append(
            SimilarityLink(
                first=first,
                second=second,
                distance=cost,
                score=score,
            )
        )
        degrees[first] += 1
        degrees[second] += 1

    return links
