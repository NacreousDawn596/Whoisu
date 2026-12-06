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


def compare_objects(
    detections: list[Detection],
    threshold: float = 0.22,
    max_center_distance: float = 0.38,
    max_links_per_object: int = 1,
    excluded_families: tuple[str, ...] = ("PERSON",),
) -> list[SimilarityLink]:
    """Pair nearby, same-family objects with similar visual proportions.

    Open-vocabulary detections are rectangular boxes, not image contours, so
    matching their synthetic rectangle contours with Hu moments was misleading:
    almost every box looked like every other box. We instead compare box aspect
    ratios and spatial proximity, then keep a sparse nearest-neighbour matching.

    `threshold` is the maximum log-aspect-ratio distance. A lower value is
    stricter. `max_center_distance` is expressed as a fraction of the frame
    diagonal. People are excluded by default because linking a crowd creates
    distracting lines; they are summarized as a group in the HUD instead.
    """
    if len(detections) < 2:
        return []

    all_x = [item.center[0] for item in detections]
    all_y = [item.center[1] for item in detections]
    # Use the actual scene extent rather than the entire image dimensions.
    scene_diagonal = math.hypot(
        max(all_x) - min(all_x), max(all_y) - min(all_y)
    )
    if scene_diagonal <= 0:
        return []

    candidates: list[tuple[float, float, int, int]] = []
    for first in range(len(detections)):
        a = detections[first]
        if a.family.upper() in excluded_families:
            continue
        for second in range(first + 1, len(detections)):
            b = detections[second]
            if a.family != b.family:
                continue

            spatial_distance = math.dist(a.center, b.center) / scene_diagonal
            if spatial_distance > max_center_distance:
                continue

            shape_distance = _aspect_distance(a, b)
            if shape_distance > threshold:
                continue

            # Prefer close visual matches, with a small preference for neighbours.
            cost = shape_distance + spatial_distance * 0.10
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
