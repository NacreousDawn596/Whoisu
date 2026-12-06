"""Cinematic, low-clutter scene HUD with family-coded similarity links."""
from __future__ import annotations

from collections import defaultdict
import hashlib

import cv2
import numpy as np

from .commentary import make_observation
from .detection import Detection
from .matching import compare_objects


INK = (12, 16, 22)
PANEL = (16, 22, 30)
WHITE = (230, 236, 242)
MUTED = (145, 158, 173)
FAINT = (67, 81, 96)
ACCENT = (72, 112, 246)  # BGR: restrained electric blue
PALETTE = (
    (164, 190, 98),
    (77, 158, 214),
    (177, 126, 199),
    (95, 178, 145),
    (105, 143, 235),
    (188, 159, 92),
    (142, 164, 215),
    (112, 180, 190),
)


def _family_color(family: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(family.upper().encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _rounded_shape(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    radius: int,
    color: tuple[int, int, int],
) -> None:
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


def _glass_panel(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    alpha: float = 0.82,
    accent: tuple[int, int, int] = ACCENT,
) -> None:
    height_image, width_image = image.shape[:2]
    x = max(4, min(width_image - 8, x))
    y = max(4, min(height_image - 8, y))
    width = min(width, width_image - x - 4)
    height = min(height, height_image - y - 4)
    if width < 80 or height < 32:
        return

    layer = image.copy()
    _rounded_shape(layer, x, y, width, height, 8, PANEL)
    roi = image[y:y + height, x:x + width]
    layer_roi = layer[y:y + height, x:x + width]
    cv2.addWeighted(layer_roi, alpha, roi, 1.0 - alpha, 0, roi)

    # Hairline frame and a small accent marker, rather than a thick red rail.
    cv2.rectangle(
        image, (x + 1, y + 1), (x + width - 2, y + height - 2),
        FAINT, 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (x + 12, y + 2), (x + 44, y + 2),
        accent, 2, cv2.LINE_AA,
    )


def _draw_brackets(
    image: np.ndarray,
    detection: Detection,
    color: tuple[int, int, int],
) -> None:
    x, y, width, height = detection.bbox
    if width < 5 or height < 5:
        return
    # Keep the geometry inside the actual image.
    x = max(0, min(image.shape[1] - 1, x))
    y = max(0, min(image.shape[0] - 1, y))
    length = max(5, min(12, int(min(width, height) * 0.22)))
    thickness = 1
    corners = (
        (x, y, 1, 1),
        (x + width, y, -1, 1),
        (x, y + height, 1, -1),
        (x + width, y + height, -1, -1),
    )
    for px, py, sx, sy in corners:
        cv2.line(image, (px, py), (px + sx * length, py),
                 color, thickness, cv2.LINE_AA)
        cv2.line(image, (px, py), (px, py + sy * length),
                 color, thickness, cv2.LINE_AA)


def _draw_id(image: np.ndarray, detection: Detection, fallback_id: int) -> None:
    x, y, _, _ = detection.bbox
    object_id = detection.object_id or fallback_id
    text = f"{object_id:03d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.34
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, 1)
    tag_width = text_width + 11
    tag_height = text_height + baseline + 6
    px = max(2, min(image.shape[1] - tag_width - 2, x))
    py = max(2, min(image.shape[0] - tag_height - 2, y - tag_height - 2))
    color = _family_color(detection.family)

    _rounded_shape(image, px, py, tag_width, tag_height, 4, INK)
    cv2.line(image, (px + 1, py + 4), (px + 1, py + tag_height - 4),
             color, 2, cv2.LINE_AA)
    cv2.putText(image, text, (px + 6, py + text_height + 2),
                font, scale, WHITE, 1, cv2.LINE_AA)


def _draw_links(
    image: np.ndarray,
    detections: list[Detection],
    threshold: float,
    max_links: int = 12,
) -> int:
    links = compare_objects(
        detections,
        threshold=threshold,
        max_size_multiple=5.0,
        max_links_per_object=1,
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

        midpoint = (
            (first.center[0] + second.center[0]) // 2,
            (first.center[1] + second.center[1]) // 2,
        )
        cv2.circle(layer, midpoint, 2, color, -1, cv2.LINE_AA)
        cv2.circle(layer, first.center, 3, color, 1, cv2.LINE_AA)
        cv2.circle(layer, second.center, 3, color, 1, cv2.LINE_AA)

    cv2.addWeighted(layer, 0.54, image, 0.46, 0, image)
    return len(links)


def _group_observations(
    detections: list[Detection],
    frame_shape: tuple[int, ...],
    max_notes: int,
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
        object_id = representative.object_id or index + 1
        count = len(items)

        if family == "PERSON" and count >= 3:
            note = "people everywhere. this place is busy."
        else:
            note = make_observation(
                representative,
                occurrence_count=count,
                frame_shape=frame_shape,
            )

        # Prioritize people, then repeated families, then unusual singletons.
        priority = (
            3 if family == "PERSON" else 2 if count > 1 else 1,
            representative.confidence or 0.0,
            min(count, 30),
        )
        ranked.append((priority, family, object_id, count, note))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [
        (family, object_id, count, note)
        for _, family, object_id, count, note in ranked[:max_notes]
    ]


def _draw_header(
    image: np.ndarray,
    detections: list[Detection],
    family_count: int,
    link_count: int,
) -> None:
    x, y, width, height = 14, 14, min(246, image.shape[1] - 28), 82
    _glass_panel(image, x, y, width, height, alpha=0.84)

    font = cv2.FONT_HERSHEY_SIMPLEX
    people_count = sum(
        1 for detection in detections if detection.family.upper() == "PERSON"
    )
    cv2.putText(image, "WHOISU", (x + 13, y + 22),
                font, 0.55, WHITE, 1, cv2.LINE_AA)
    cv2.putText(image, "VISUAL INTELLIGENCE", (x + 91, y + 21),
                font, 0.31, ACCENT, 1, cv2.LINE_AA)
    cv2.line(image, (x + 12, y + 31), (x + width - 12, y + 31),
             FAINT, 1, cv2.LINE_AA)

    stats = (
        f"{len(detections):03d} OBJECTS",
        f"{people_count:02d} PEOPLE   {family_count:02d} FAMILIES",
        f"{link_count:02d} CONNECTIONS",
    )
    for index, value in enumerate(stats):
        cv2.putText(image, value, (x + 13, y + 47 + index * 12),
                    font, 0.32, WHITE if index == 0 else MUTED,
                    1, cv2.LINE_AA)
    cv2.circle(image, (x + width - 14, y + 15), 3,
               (93, 194, 133), -1, cv2.LINE_AA)


def _draw_observations(
    image: np.ndarray,
    notes: list[tuple[str, int, int, str]],
) -> None:
    if not notes:
        return
    height, width = image.shape[:2]
    panel_width = min(306, max(225, int(width * 0.30)))
    visible = notes[:3]
    row_height = 39
    panel_height = 41 + len(visible) * row_height + 8
    x = max(10, width - panel_width - 14)
    y = max(12, height - panel_height - 14)

    _glass_panel(image, x, y, panel_width, panel_height, alpha=0.86)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, "FIELD NOTES", (x + 13, y + 21),
                font, 0.42, WHITE, 1, cv2.LINE_AA)
    cv2.putText(image, f"{len(notes):02d} ENTRIES",
                (x + panel_width - 85, y + 21),
                font, 0.29, MUTED, 1, cv2.LINE_AA)
    cv2.line(image, (x + 12, y + 29), (x + panel_width - 12, y + 29),
             FAINT, 1, cv2.LINE_AA)

    for index, (family, object_id, count, note) in enumerate(visible):
        row_y = y + 36 + index * row_height
        color = _family_color(family)
        cv2.circle(image, (x + 17, row_y + 8), 3, color, -1, cv2.LINE_AA)
        title = family[:18]
        if count > 1:
            title += f"  ×{count}"
        cv2.putText(image, title, (x + 27, row_y + 11),
                    font, 0.31, color, 1, cv2.LINE_AA)
        cv2.putText(image, f"#{object_id:03d}  {note[:34]}",
                    (x + 27, row_y + 26),
                    font, 0.30, WHITE, 1, cv2.LINE_AA)
        if index < len(visible) - 1:
            cv2.line(image, (x + 12, row_y + 33),
                     (x + panel_width - 12, row_y + 33),
                     (43, 54, 66), 1, cv2.LINE_AA)


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
    max_labels: int = 3,
    max_visible_boxes: int = 48,
) -> np.ndarray:
    """Draw a restrained intelligence-style HUD over the untouched source frame."""
    output = frame.copy()

    # Rank for visibility, but retain the complete detections list for stats
    # and family matching. This prevents a high-recall scan from becoming noise.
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
    visible_set = set(visible_indices)

    link_count = (
        _draw_links(output, detections, similarity_threshold)
        if show_links else 0
    )

    # Brackets use family colours, while links remain even more subdued.
    for index in visible_indices:
        detection = detections[index]
        color = _family_color(detection.family)
        _draw_brackets(output, detection, color)

    # Only a small number of IDs: enough to inspect, not enough to clutter.
    for index in ranked_indices[:min(16, len(ranked_indices))]:
        _draw_id(output, detections[index], index + 1)

    if show_hud:
        family_count = len({item.family.upper() for item in detections})
        _draw_header(output, detections, family_count, link_count)
        notes = _group_observations(detections, output.shape, max_labels)
        _draw_observations(output, notes)

    return output
