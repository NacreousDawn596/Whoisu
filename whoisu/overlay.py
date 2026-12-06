"""Rich, cinematic HUD with family links, registry and observer notes."""
from __future__ import annotations

from collections import defaultdict
import hashlib

import cv2
import numpy as np

from .commentary import make_observation
from .detection import Detection
from .matching import compare_objects


# All OpenCV colours are BGR.
INK = (10, 15, 22)
PANEL = (15, 22, 31)
PANEL_EDGE = (67, 82, 99)
WHITE = (231, 237, 244)
MUTED = (145, 161, 178)
DIM = (81, 98, 116)
ACCENT = (83, 150, 245)
GOOD = (91, 197, 145)
PALETTE = (
    (167, 194, 105),
    (79, 165, 224),
    (186, 133, 207),
    (92, 188, 151),
    (104, 145, 241),
    (192, 165, 96),
    (151, 175, 224),
    (111, 190, 200),
    (205, 126, 105),
    (147, 174, 126),
)


def _family_color(family: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(family.upper().encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _clip_rect(image: np.ndarray, x: int, y: int, w: int, h: int):
    height, width = image.shape[:2]
    x = max(2, min(width - 3, x))
    y = max(2, min(height - 3, y))
    w = max(0, min(w, width - x - 2))
    h = max(0, min(h, height - y - 2))
    return x, y, w, h


def _rounded_rect(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
    radius: int = 7,
) -> None:
    x, y, width, height = rect
    if width < 4 or height < 4:
        return
    radius = max(2, min(radius, width // 2, height // 2))
    cv2.rectangle(image, (x + radius, y), (x + width - radius, y + height), color, -1)
    cv2.rectangle(image, (x, y + radius), (x + width, y + height - radius), color, -1)
    for cx, cy in (
        (x + radius, y + radius),
        (x + width - radius, y + radius),
        (x + radius, y + height - radius),
        (x + width - radius, y + height - radius),
    ):
        cv2.circle(image, (cx, cy), radius, color, -1, cv2.LINE_AA)


def _panel(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    alpha: float = 0.84,
    accent: tuple[int, int, int] = ACCENT,
) -> tuple[int, int, int, int]:
    x, y, width, height = _clip_rect(image, *rect)
    if width < 100 or height < 34:
        return x, y, width, height

    overlay = image.copy()
    _rounded_rect(overlay, (x, y, width, height), PANEL, radius=8)
    roi = image[y:y + height, x:x + width]
    overlay_roi = overlay[y:y + height, x:x + width]
    cv2.addWeighted(overlay_roi, alpha, roi, 1.0 - alpha, 0, roi)

    cv2.rectangle(
        image, (x, y), (x + width - 1, y + height - 1),
        PANEL_EDGE, 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (x + 12, y + 2), (x + min(width - 12, 49), y + 2),
        accent, 2, cv2.LINE_AA,
    )
    return x, y, width, height


def _draw_frame_guides(image: np.ndarray) -> None:
    """Add quiet viewfinder corners and edge ticks for a more complete HUD."""
    height, width = image.shape[:2]
    margin = 10
    length = max(12, min(28, width // 40))
    color = (77, 93, 112)
    for x, y, sx, sy in (
        (margin, margin, 1, 1),
        (width - margin, margin, -1, 1),
        (margin, height - margin, 1, -1),
        (width - margin, height - margin, -1, -1),
    ):
        cv2.line(image, (x, y), (x + sx * length, y), color, 1, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, y + sy * length), color, 1, cv2.LINE_AA)

    # Small calibration ticks; intentionally sparse.
    for index in range(1, 12):
        x = margin + int((width - 2 * margin) * index / 12)
        tick = 5 if index % 3 else 9
        cv2.line(image, (x, margin), (x, margin + tick), (53, 67, 83), 1)
        cv2.line(image, (x, height - margin), (x, height - margin - tick),
                 (53, 67, 83), 1)


def _draw_detection_box(
    image: np.ndarray,
    detection: Detection,
    color: tuple[int, int, int],
    emphasize: bool = False,
) -> None:
    x, y, width, height = detection.bbox
    if width < 5 or height < 5:
        return
    x1, y1 = max(0, x), max(0, y)
    x2 = min(image.shape[1] - 1, x + width)
    y2 = min(image.shape[0] - 1, y + height)
    if x2 <= x1 or y2 <= y1:
        return

    # Light full perimeter gives the frame more structure; brighter brackets
    # retain the targeting-system feel without thick, opaque rectangles.
    tint = image.copy()
    cv2.rectangle(tint, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.addWeighted(tint, 0.22 if not emphasize else 0.36,
                    image, 0.78 if not emphasize else 0.64, 0, image)

    corner = max(6, min(17, int(min(width, height) * 0.22)))
    thickness = 2 if emphasize else 1
    for px, py, sx, sy in (
        (x1, y1, 1, 1), (x2, y1, -1, 1),
        (x1, y2, 1, -1), (x2, y2, -1, -1),
    ):
        cv2.line(image, (px, py), (px + sx * corner, py),
                 color, thickness, cv2.LINE_AA)
        cv2.line(image, (px, py), (px, py + sy * corner),
                 color, thickness, cv2.LINE_AA)

    cv2.circle(image, detection.center, 2, color, -1, cv2.LINE_AA)


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (
        a[0] + a[2] < b[0] or b[0] + b[2] < a[0]
        or a[1] + a[3] < b[1] or b[1] + b[3] < a[1]
    )


def _draw_object_label(
    image: np.ndarray,
    detection: Detection,
    fallback_id: int,
    occupied: list[tuple[int, int, int, int]],
) -> bool:
    object_id = detection.object_id or fallback_id
    family = detection.family.upper().replace("_", " ")
    color = _family_color(family)
    confidence = (
        f" {detection.confidence:.0%}"
        if detection.confidence is not None else ""
    )
    text = f"#{object_id:03d}  {family[:18]}{confidence}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.34
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, 1)
    width = text_width + 12
    height = text_height + baseline + 8
    x, y, box_width, box_height = detection.bbox
    x = max(3, min(image.shape[1] - width - 3, x))

    candidates = [
        (x, y - height - 4),
        (x, y + box_height + 4),
        (x + box_width - width, y - height - 4),
        (x + box_width - width, y + box_height + 4),
    ]
    for lx, ly in candidates:
        lx = max(3, min(image.shape[1] - width - 3, lx))
        ly = max(3, min(image.shape[0] - height - 3, ly))
        rect = (lx, ly, width, height)
        if any(_overlaps(rect, item) for item in occupied):
            continue
        _rounded_rect(image, rect, INK, radius=4)
        cv2.rectangle(image, (lx, ly), (lx + width - 1, ly + height - 1),
                      (51, 65, 82), 1, cv2.LINE_AA)
        cv2.line(image, (lx + 1, ly + 4), (lx + 1, ly + height - 4),
                 color, 2, cv2.LINE_AA)
        cv2.putText(image, text, (lx + 6, ly + text_height + 3),
                    font, scale, WHITE, 1, cv2.LINE_AA)
        occupied.append(rect)
        return True
    return False


def _draw_similarity(
    image: np.ndarray,
    detections: list[Detection],
    threshold: float,
    max_links: int = 22,
) -> int:
    links = compare_objects(
        detections,
        threshold=threshold,
        max_size_multiple=6.5,
        max_links_per_object=2,
    )
    links = sorted(links, key=lambda item: item.score, reverse=True)[:max_links]
    if not links:
        return 0

    layer = image.copy()
    for link in links:
        first = detections[link.first]
        second = detections[link.second]
        color = _family_color(first.family)
        cv2.line(layer, first.center, second.center, color, 1, cv2.LINE_AA)
        cv2.circle(layer, first.center, 3, color, 1, cv2.LINE_AA)
        cv2.circle(layer, second.center, 3, color, 1, cv2.LINE_AA)
        midpoint = (
            (first.center[0] + second.center[0]) // 2,
            (first.center[1] + second.center[1]) // 2,
        )
        cv2.circle(layer, midpoint, 2, color, -1, cv2.LINE_AA)

    cv2.addWeighted(layer, 0.68, image, 0.32, 0, image)
    return len(links)


def _family_summary(detections: list[Detection]):
    groups: dict[str, list[Detection]] = defaultdict(list)
    for detection in detections:
        groups[detection.family.upper()].append(detection)
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    return groups, ordered


def _draw_header(
    image: np.ndarray,
    detections: list[Detection],
    family_count: int,
    link_count: int,
    profile: str,
) -> tuple[int, int, int, int]:
    width = min(270, max(226, image.shape[1] // 4))
    x, y, w, h = _panel(image, (16, 16, width, 94), alpha=0.88)
    if w < 100:
        return x, y, w, h

    font = cv2.FONT_HERSHEY_SIMPLEX
    people_count = sum(
        1 for item in detections if item.family.upper() == "PERSON"
    )
    cv2.putText(image, "WHOISU", (x + 13, y + 23),
                font, 0.60, WHITE, 1, cv2.LINE_AA)
    cv2.putText(image, "/ SCENE INTELLIGENCE", (x + 93, y + 22),
                font, 0.32, ACCENT, 1, cv2.LINE_AA)
    cv2.circle(image, (x + w - 15, y + 16), 3, GOOD, -1, cv2.LINE_AA)
    cv2.line(image, (x + 12, y + 32), (x + w - 12, y + 32), DIM, 1)

    stats = (
        f"OBJECTS   {len(detections):03d}",
        f"PEOPLE    {people_count:03d}    TYPES {family_count:02d}",
        f"LINKS     {link_count:03d}    MODE {profile.upper()}",
    )
    for index, stat in enumerate(stats):
        cv2.putText(image, stat, (x + 13, y + 50 + index * 13),
                    font, 0.34, WHITE if index == 0 else MUTED,
                    1, cv2.LINE_AA)
    return x, y, w, h


def _draw_family_registry(
    image: np.ndarray,
    ordered_groups: list[tuple[str, list[Detection]]],
    occupied: list[tuple[int, int, int, int]],
    max_rows: int = 6,
) -> tuple[int, int, int, int] | None:
    height, width = image.shape[:2]
    if width < 520 or height < 240 or not ordered_groups:
        return None

    panel_width = min(224, max(186, width // 4))
    rows = ordered_groups[:max_rows]
    panel_height = 45 + len(rows) * 22
    x = width - panel_width - 16
    y = 16
    # If it collides with the status panel on a narrow frame, move it below.
    rect = (x, y, panel_width, panel_height)
    if any(_overlaps(rect, item) for item in occupied):
        y = 122
        rect = (x, y, panel_width, panel_height)

    px, py, pw, ph = _panel(image, rect, alpha=0.87)
    if pw < 100:
        return None
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, "FAMILY REGISTRY", (px + 12, py + 20),
                font, 0.39, WHITE, 1, cv2.LINE_AA)
    cv2.putText(image, "COUNT", (px + pw - 43, py + 20),
                font, 0.27, MUTED, 1, cv2.LINE_AA)
    cv2.line(image, (px + 11, py + 28), (px + pw - 11, py + 28), DIM, 1)

    max_count = max(len(items) for _, items in rows)
    for index, (family, items) in enumerate(rows):
        row_y = py + 39 + index * 22
        color = _family_color(family)
        cv2.circle(image, (px + 15, row_y - 3), 3, color, -1, cv2.LINE_AA)
        label = family[:17]
        cv2.putText(image, label, (px + 25, row_y),
                    font, 0.31, WHITE, 1, cv2.LINE_AA)
        count_text = f"{len(items):02d}"
        (tw, _), _ = cv2.getTextSize(count_text, font, 0.31, 1)
        cv2.putText(image, count_text, (px + pw - tw - 13, row_y),
                    font, 0.31, color, 1, cv2.LINE_AA)
        bar_x = px + 25
        bar_y = row_y + 5
        bar_width = max(20, pw - 62)
        cv2.line(image, (bar_x, bar_y), (bar_x + bar_width, bar_y),
                 (42, 53, 66), 2, cv2.LINE_AA)
        cv2.line(image, (bar_x, bar_y),
                 (bar_x + int(bar_width * len(items) / max_count), bar_y),
                 color, 2, cv2.LINE_AA)

    occupied.append((px, py, pw, ph))
    return px, py, pw, ph


def _draw_observer_panel(
    image: np.ndarray,
    notes: list[tuple[str, int, int, str]],
    occupied: list[tuple[int, int, int, int]],
    max_rows: int = 4,
) -> tuple[int, int, int, int] | None:
    if not notes:
        return None
    height, width = image.shape[:2]
    panel_width = min(338, max(260, int(width * 0.34)))
    visible = notes[:max_rows]
    row_height = 38
    panel_height = 42 + len(visible) * row_height + 8
    x = width - panel_width - 16
    y = height - panel_height - 16
    rect = (x, y, panel_width, panel_height)
    if any(_overlaps(rect, item) for item in occupied):
        # Left-bottom is the fallback when the family registry is tall.
        x = 16
        rect = (x, y, panel_width, panel_height)

    px, py, pw, ph = _panel(image, rect, alpha=0.89, accent=ACCENT)
    if pw < 100:
        return None
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, "OBSERVER NOTES", (px + 13, py + 21),
                font, 0.42, WHITE, 1, cv2.LINE_AA)
    cv2.putText(image, f"{len(notes):02d} SIGNALS",
                (px + pw - 78, py + 21), font, 0.28, MUTED, 1, cv2.LINE_AA)
    cv2.line(image, (px + 12, py + 30), (px + pw - 12, py + 30), DIM, 1)

    for index, (family, object_id, count, note) in enumerate(visible):
        row_y = py + 43 + index * row_height
        color = _family_color(family)
        cv2.circle(image, (px + 16, row_y - 2), 3, color, -1, cv2.LINE_AA)
        title = family[:18] + (f"  x{count}" if count > 1 else "")
        cv2.putText(image, title, (px + 27, row_y + 1),
                    font, 0.32, color, 1, cv2.LINE_AA)
        cv2.putText(image, f"#{object_id:03d}  {note[:42]}",
                    (px + 27, row_y + 16), font, 0.31, WHITE, 1, cv2.LINE_AA)
        if index < len(visible) - 1:
            cv2.line(image, (px + 12, row_y + 24),
                     (px + pw - 12, row_y + 24), (43, 55, 69), 1)

    occupied.append((px, py, pw, ph))
    return px, py, pw, ph


def _draw_footer(
    image: np.ndarray,
    detections: list[Detection],
    link_count: int,
    profile: str,
) -> None:
    height, width = image.shape[:2]
    panel_height = 25
    y = height - 36
    x = 16
    panel_width = min(width - 32, 430)
    _panel(image, (x, y, panel_width, panel_height), alpha=0.78, accent=ACCENT)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = (
        f"SCAN // {profile.upper()}     "
        f"TRACKED {len(detections):03d}     "
        f"FAMILY LINKS {link_count:02d}"
    )
    cv2.putText(image, text, (x + 11, y + 17),
                font, 0.29, MUTED, 1, cv2.LINE_AA)


def _observations(
    detections: list[Detection],
    frame_shape: tuple[int, ...],
    limit: int,
) -> list[tuple[str, int, int, str]]:
    groups: dict[str, list[tuple[int, Detection]]] = defaultdict(list)
    for index, detection in enumerate(detections):
        groups[detection.family.upper()].append((index, detection))

    ranked = []
    for family, items in groups.items():
        index, representative = max(
            items,
            key=lambda pair: (
                pair[1].confidence if pair[1].confidence is not None else 0.0,
                pair[1].area,
            ),
        )
        count = len(items)
        object_id = representative.object_id or index + 1
        if family == "PERSON" and count >= 3:
            note = "people everywhere. this place is busy."
        else:
            note = make_observation(
                representative, occurrence_count=count, frame_shape=frame_shape
            )
        priority = (
            3 if family == "PERSON" else 2 if count > 1 else 1,
            min(count, 50),
            representative.confidence or 0.0,
        )
        ranked.append((priority, family, object_id, count, note))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [
        (family, object_id, count, note)
        for _, family, object_id, count, note in ranked[:limit]
    ]


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
    max_labels: int = 8,
    max_visible_boxes: int = 90,
) -> np.ndarray:
    """Render a fuller, information-rich HUD while preserving image readability."""
    output = frame.copy()
    _, ordered_groups = _family_summary(detections)

    ranked_indices = sorted(
        range(len(detections)),
        key=lambda index: (
            detections[index].confidence
            if detections[index].confidence is not None else 0.0,
            np.sqrt(max(detections[index].area, 1.0)),
        ),
        reverse=True,
    )
    visible_indices = ranked_indices[:max_visible_boxes]
    visible_detections = [detections[index] for index in visible_indices]

    link_count = (
        _draw_similarity(output, visible_detections, similarity_threshold)
        if show_links else 0
    )

    # A complete soft outline plus strong family-coloured corners adds presence
    # without returning to opaque red rectangles.
    for rank, index in enumerate(visible_indices):
        detection = detections[index]
        _draw_detection_box(
            output, detection, _family_color(detection.family),
            emphasize=rank < 18,
        )

    occupied: list[tuple[int, int, int, int]] = []
    if show_hud:
        header_rect = _draw_header(
            output, detections, len(ordered_groups), link_count, "FAST"
        )
        occupied.append(header_rect)
        family_rect = _draw_family_registry(output, ordered_groups, occupied)
        notes = _observations(detections, output.shape, max_labels)
        _draw_observer_panel(output, notes, occupied, max_rows=4)
    else:
        family_rect = None

    # Object callouts now carry the category, not just an unexplained number.
    # Place labels greedily in available space and skip collisions with panels.
    for index in ranked_indices[:min(34, len(ranked_indices))]:
        _draw_object_label(
            output, detections[index], index + 1, occupied
        )

    _draw_frame_guides(output)
    if show_hud:
        _draw_footer(output, detections, link_count, "FAST")

    return output
