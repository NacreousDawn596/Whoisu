"""Readable grouped HUD overlays for detections."""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from .detection import Detection
from .matching import compare_objects


RED = (45, 45, 245)
DIM_RED = (35, 35, 150)
WHITE = (235, 235, 235)
DARK = (12, 12, 18)


def _draw_corner_box(
    image: np.ndarray, box: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    x, y, w, h = box
    length = max(6, min(20, min(w, h) // 3))
    for px, py, sx, sy in (
        (x, y, 1, 1), (x + w, y, -1, 1),
        (x, y + h, 1, -1), (x + w, y + h, -1, -1),
    ):
        cv2.line(image, (px, py), (px + sx * length, py), color, 2, cv2.LINE_AA)
        cv2.line(image, (px, py), (px, py + sy * length), color, 2, cv2.LINE_AA)


def _put_smart_label(
    image: np.ndarray,
    text: str,
    detection: Detection,
    occupied: list[tuple[int, int, int, int]],
) -> bool:
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_PLAIN
    scale, thickness = 0.92, 1
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )
    x, y, box_width, box_height = detection.bbox
    label_width = min(width - 8, text_width + 10)
    label_height = text_height + baseline + 7
    x = max(4, min(width - label_width - 4, x))

    candidates = [
        (x, y - label_height - 5),
        (x, y + box_height + 5),
        (max(4, x - label_width - 8), y),
        (min(width - label_width - 4, x + box_width + 8), y),
    ]

    def overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (
            a[0] + a[2] < b[0] or b[0] + b[2] < a[0]
            or a[1] + a[3] < b[1] or b[1] + b[3] < a[1]
        )

    for lx, ly in candidates:
        ly = max(4, min(height - label_height - 4, ly))
        rect = (lx, ly, label_width, label_height)
        if any(overlaps(rect, other) for other in occupied):
            continue
        cv2.rectangle(
            image, (lx, ly), (lx + label_width, ly + label_height),
            DARK, -1,
        )
        cv2.rectangle(
            image, (lx, ly), (lx + label_width, ly + label_height),
            RED, 1,
        )
        cv2.putText(
            image, text, (lx + 5, ly + text_height + 2),
            font, scale, RED, thickness, cv2.LINE_AA,
        )
        anchor = (detection.center[0], detection.bbox[1])
        nearest = (
            min(max(anchor[0], lx), lx + label_width),
            min(max(anchor[1], ly), ly + label_height),
        )
        cv2.line(image, nearest, anchor, RED, 1, cv2.LINE_AA)
        occupied.append(rect)
        return True
    return False


def _sparse_links(detections: list[Detection], threshold: float):
    """Keep a sparse matching instead of drawing a dense spaghetti graph."""
    candidates = sorted(
        compare_objects(detections, threshold),
        key=lambda link: link.score,
        reverse=True,
    )
    selected = []
    degree: set[int] = set()
    for link in candidates:
        if link.first in degree or link.second in degree:
            continue
        selected.append(link)
        degree.add(link.first)
        degree.add(link.second)
    return selected


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
    max_labels: int = 14,
) -> np.ndarray:
    """Draw detections, occurrence groups, and unique-object callouts."""
    output = frame.copy()
    height, width = output.shape[:2]
    grouped: dict[str, list[tuple[int, Detection]]] = defaultdict(list)
    for index, detection in enumerate(detections):
        grouped[detection.family].append((index, detection))

    unique_count = sum(1 for items in grouped.values() if len(items) == 1)
    repeated_count = sum(1 for items in grouped.values() if len(items) > 1)

    links = _sparse_links(detections, similarity_threshold) if show_links else []
    for link in links:
        start, end = detections[link.first].center, detections[link.second].center
        cv2.line(output, start, end, DIM_RED, 1, cv2.LINE_AA)
        midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        cv2.putText(
            output, f"{link.score:.0f}%", midpoint,
            cv2.FONT_HERSHEY_PLAIN, 0.78, RED, 1, cv2.LINE_AA,
        )

    # Draw all boxes first; keep their geometry visible even when text is grouped.
    for detection in detections:
        _draw_corner_box(output, detection.bbox, RED)
        cv2.circle(output, detection.center, 2, RED, -1, cv2.LINE_AA)

    # Give every item a tiny index tag. Class text is grouped to avoid crowd-label overlap.
    for index, detection in enumerate(detections, start=1):
        x, y, _, _ = detection.bbox
        cv2.putText(
            output, f"#{detection.object_id or index:03d}",
            (x + 3, min(height - 3, y + 13)),
            cv2.FONT_HERSHEY_PLAIN, 0.65, WHITE, 1, cv2.LINE_AA,
        )

    label_candidates = []
    for family, items in grouped.items():
        if len(items) >= 4:
            representative = max(
                items,
                key=lambda pair: (
                    pair[1].confidence or 0.0,
                    pair[1].area,
                ),
            )
            text = f"{family}  x{len(items)}  REPEATED"
            priority = max(
                item.confidence or 0.0 for _, item in items
            ) + 0.3
            label_candidates.append((priority, text, representative[1]))
        else:
            for index, detection in items:
                object_id = detection.object_id or (index + 1)
                confidence = (
                    f"  {detection.confidence:.0%}"
                    if detection.confidence is not None else ""
                )
                if len(items) == 1:
                    text = f"OBJECT-{object_id:03d}  UNIQUE  {family}{confidence}"
                    priority = 1.0 + (detection.confidence or 0.0)
                else:
                    text = (
                        f"OBJECT-{object_id:03d}  {family}  "
                        f"x{len(items)}{confidence}"
                    )
                    priority = 0.5 + (detection.confidence or 0.0)
                label_candidates.append((priority, text, detection))

    label_candidates.sort(key=lambda item: item[0], reverse=True)
    occupied: list[tuple[int, int, int, int]] = []
    # Reserve the top-left HUD region so callouts do not land underneath it.
    if show_hud:
        occupied.append((8, 8, 254, 82))

    shown = 0
    for _, text, detection in label_candidates:
        if shown >= max_labels:
            break
        if _put_smart_label(output, text, detection, occupied):
            shown += 1

    if show_hud:
        panel = output.copy()
        cv2.rectangle(panel, (12, 12), (260, 88), DARK, -1)
        cv2.addWeighted(panel, 0.62, output, 0.38, 0, output)
        cv2.putText(output, "WHOISU // SCENE SCAN", (22, 34),
                    cv2.FONT_HERSHEY_PLAIN, 1.15, RED, 1, cv2.LINE_AA)
        cv2.putText(output, f"OBJECTS: {len(detections):03d}", (22, 53),
                    cv2.FONT_HERSHEY_PLAIN, 0.92, WHITE, 1, cv2.LINE_AA)
        cv2.putText(output, f"SINGLES: {unique_count:02d}  REPEATED GROUPS: {repeated_count:02d}",
                    (22, 70), cv2.FONT_HERSHEY_PLAIN, 0.82, WHITE, 1, cv2.LINE_AA)
        cv2.putText(output, f"LINKS: {len(links):02d}", (22, 83),
                    cv2.FONT_HERSHEY_PLAIN, 0.75, WHITE, 1, cv2.LINE_AA)

    return output
