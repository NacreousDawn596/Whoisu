"""Draw the WHOISU red HUD over a copy of the source frame."""

from __future__ import annotations

import cv2
import numpy as np

from .detection import Detection
from .matching import compare_objects


RED = (45, 45, 245)
DIM_RED = (30, 30, 155)
WHITE = (220, 220, 220)
DARK = (12, 12, 18)


def _draw_corner_box(
    image: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int]
) -> None:
    x, y, w, h = box
    length = max(8, min(22, min(w, h) // 3))
    thickness = 2
    # Short corner brackets feel lighter than a full heavy rectangle.
    for px, py, sx, sy in (
        (x, y, 1, 1), (x + w, y, -1, 1),
        (x, y + h, 1, -1), (x + w, y + h, -1, -1),
    ):
        cv2.line(image, (px, py), (px + sx * length, py), color, thickness, cv2.LINE_AA)
        cv2.line(image, (px, py), (px, py + sy * length), color, thickness, cv2.LINE_AA)


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
) -> np.ndarray:
    """Return an annotated copy; never modifies the caller's original frame."""
    output = frame.copy()
    links = compare_objects(detections, similarity_threshold) if show_links else []

    if show_links:
        for link in links:
            start = detections[link.first].center
            end = detections[link.second].center
            cv2.line(output, start, end, DIM_RED, 1, cv2.LINE_AA)
            midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
            cv2.putText(
                output, f"{link.score:.0f}%", midpoint,
                cv2.FONT_HERSHEY_PLAIN, 0.8, RED, 1, cv2.LINE_AA,
            )

    for index, detection in enumerate(detections, start=1):
        object_id = detection.object_id or index
        x, y, w, h = detection.bbox
        _draw_corner_box(output, detection.bbox, RED)

        label = f"OBJECT-{object_id:03d}"
        family = detection.family
        label_y = max(15, y - 9)
        cv2.putText(
            output, label, (x, label_y), cv2.FONT_HERSHEY_PLAIN,
            0.95, RED, 1, cv2.LINE_AA,
        )
        cv2.putText(
            output, family, (x, min(output.shape[0] - 5, y + h + 15)),
            cv2.FONT_HERSHEY_PLAIN, 0.9, RED, 1, cv2.LINE_AA,
        )

        # A fine leader line anchors the label to the detected contour.
        anchor = (x + w // 2, y)
        cv2.line(output, (x, label_y + 3), anchor, RED, 1, cv2.LINE_AA)
        cv2.circle(output, detection.center, 2, RED, -1, cv2.LINE_AA)

    if show_hud:
        height, width = output.shape[:2]
        panel = output.copy()
        cv2.rectangle(panel, (12, 12), (230, 76), DARK, -1)
        cv2.addWeighted(panel, 0.58, output, 0.42, 0, output)
        cv2.putText(output, "WHOISU // VISION", (22, 34),
                    cv2.FONT_HERSHEY_PLAIN, 1.15, RED, 1, cv2.LINE_AA)
        cv2.putText(output, f"TRACKED: {len(detections):03d}", (22, 54),
                    cv2.FONT_HERSHEY_PLAIN, 0.95, WHITE, 1, cv2.LINE_AA)
        cv2.putText(output, f"LINKS: {len(links):03d}", (22, 69),
                    cv2.FONT_HERSHEY_PLAIN, 0.85, WHITE, 1, cv2.LINE_AA)

    return output
