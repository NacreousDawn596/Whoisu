"""Minimal scene-analysis overlay with family-coloured similarity links."""
from __future__ import annotations

from collections import defaultdict
import hashlib

import cv2
import numpy as np

from .commentary import make_observation
from .detection import Detection
from .matching import compare_objects


# OpenCV colours are BGR. The palette is intentionally restrained.
INK = (13, 17, 23)
PANEL = (20, 26, 34)
WHITE = (232, 237, 242)
MUTED = (151, 164, 177)
SUBTLE = (82, 94, 108)
ACCENT = (74, 92, 245)
BOX = (82, 105, 185)
PERSON_BOX = (110, 126, 145)
PALETTE = (
    (168, 190, 91),   # muted cyan
    (73, 157, 220),   # soft blue
    (173, 126, 196),  # violet
    (91, 176, 147),   # mint
    (100, 142, 235),  # warm coral
    (180, 164, 89),   # ochre
)


def _family_color(family: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(family.upper().encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _blend_panel(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    alpha: float = 0.78,
) -> None:
    x = max(0, x)
    y = max(0, y)
    width = min(width, image.shape[1] - x)
    height = min(height, image.shape[0] - y)
    if width <= 0 or height <= 0:
        return

    roi = image[y:y + height, x:x + width]
    tint = np.empty_like(roi)
    tint[:] = PANEL
    cv2.addWeighted(tint, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.line(
        image, (x + 1, y + 1), (x + width - 2, y + 1),
        (55, 68, 84), 1, cv2.LINE_AA,
    )


def _draw_brackets(
    image: np.ndarray,
    detection: Detection,
    color: tuple[int, int, int],
) -> None:
    x, y, width, height = detection.bbox
    if width < 5 or height < 5:
        return

    length = max(5, min(13, int(min(width, height) * 0.25)))
    thickness = 1
    corners = (
        (x, y, 1, 1),
        (x + width, y, -1, 1),
        (x, y + height, 1, -1),
        (x + width, y + height, -1, -1),
    )
    for px, py, sx, sy in corners:
        cv2.line(
            image, (px, py), (px + sx * length, py),
            color, thickness, cv2.LINE_AA,
        )
        cv2.line(
            image, (px, py), (px, py + sy * length),
            color, thickness, cv2.LINE_AA,
        )


def _draw_id(image: np.ndarray, detection: Detection, fallback_id: int) -> None:
    x, y, _, _ = detection.bbox
    object_id = detection.object_id or fallback_id
    label = f"{object_id:03d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.34
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    width = text_width + 9
    height = text_height + baseline + 5
    px = max(2, min(image.shape[1] - width - 2, x))
    py = max(2, min(image.shape[0] - height - 2, y - height - 2))

    cv2.rectangle(image, (px, py), (px + width, py + height), INK, -1)
    cv2.line(image, (px, py), (px, py + height), ACCENT, 2, cv2.LINE_AA)
    cv2.putText(
        image, label, (px + 5, py + text_height + 2),
        font, scale, WHITE, 1, cv2.LINE_AA,
    )


def _draw_similarity_links(
    image: np.ndarray,
    detections: list[Detection],
    threshold: float,
) -> int:
    links = compare_objects(
        detections,
        threshold=threshold,
        max_center_distance=0.38,
        max_links_per_object=1,
    )
    if not links:
        return 0

    # Draw into a separate layer so connections sit behind the detection marks.
    layer = image.copy()
    for link in links:
        a = detections[link.first]
        b = detections[link.second]
        color = _family_color(a.family)
        cv2.line(
            layer, a.center, b.center, color, 1, cv2.LINE_AA,
        )
        cv2.circle(layer, a.center, 3, color, 1, cv2.LINE_AA)
        cv2.circle(layer, b.center, 3, color, 1, cv2.LINE_AA)

    cv2.addWeighted(layer, 0.66, image, 0.34, 0, image)
    return len(links)


def _scene_notes(
    detections: list[Detection],
    frame_shape: tuple[int, ...],
    max_notes: int,
) -> list[tuple[str, int, int, str]]:
    grouped: dict[str, list[tuple[int, Detection]]] = defaultdict(list)
    for index, detection in enumerate(detections):
        grouped[detection.family.upper()].append((index, detection))

    notes: list[tuple[int, int, float, str, int, str]] = []
    for family, items in grouped.items():
        representative_index, representative = max(
            items,
            key=lambda pair: (
                pair[1].confidence if pair[1].confidence is not None else 0.0,
                pair[1].area,
            ),
        )
        object_id = representative.object_id or representative_index + 1
        count = len(items)

        if family == "PERSON" and count >= 3:
            note = (
                "a little crowd. everyone's going somewhere."
                if count < 8
                else "people everywhere. this place is busy."
            )
        else:
            note = make_observation(
                representative,
                occurrence_count=count,
                frame_shape=frame_shape,
            )

        priority = (
            2 if family == "PERSON" else 1 if count > 1 else 0,
            count if family == "PERSON" else 0,
            representative.confidence or 0.0,
        )
        notes.append((
            priority[0], priority[1], priority[2],
            family, object_id, note,
        ))

    notes.sort(key=lambda item: item[:3], reverse=True)
    return [
        (family, object_id, count, note)
        for _, _, _, family, object_id, note in notes[:max_notes]
        for count in [len(grouped[family])]
    ]


def _draw_header(
    image: np.ndarray,
    detections: list[Detection],
    link_count: int,
) -> None:
    height, width = image.shape[:2]
    panel_width = min(226, max(184, width // 4))
    panel_height = 76
    x, y = 14, 14
    _blend_panel(image, x, y, panel_width, panel_height, alpha=0.80)

    font = cv2.FONT_HERSHEY_SIMPLEX
    people_count = sum(
        1 for detection in detections if detection.family.upper() == "PERSON"
    )
    distinct_families = len({detection.family.upper() for detection in detections})

    cv2.putText(
        image, "WHOISU", (x + 12, y + 21),
        font, 0.55, WHITE, 1, cv2.LINE_AA,
    )
    cv2.putText(
        image, "SCENE ANALYSIS", (x + 84, y + 21),
        font, 0.35, ACCENT, 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (x + 12, y + 29), (x + panel_width - 12, y + 29),
        SUBTLE, 1, cv2.LINE_AA,
    )
    stats = (
        f"{len(detections):03d} OBJECTS",
        f"{people_count:02d} PEOPLE  /  {distinct_families:02d} TYPES",
        f"{link_count:02d} SIMILARITY LINKS",
    )
    for index, stat in enumerate(stats):
        cv2.putText(
            image, stat, (x + 12, y + 44 + index * 12),
            font, 0.33, WHITE if index == 0 else MUTED,
            1, cv2.LINE_AA,
        )
    cv2.circle(image, (x + panel_width - 12, y + 14), 3, (91, 190, 124), -1)


def _draw_notes_panel(
    image: np.ndarray,
    notes: list[tuple[str, int, int, str]],
) -> None:
    if not notes:
        return

    height, width = image.shape[:2]
    panel_width = min(292, max(238, int(width * 0.29)))
    row_height = 39
    visible_notes = notes[:4]
    panel_height = 39 + len(visible_notes) * row_height + 7
    x = max(10, width - panel_width - 14)
    y = max(12, height - panel_height - 14)
    _blend_panel(image, x, y, panel_width, panel_height, alpha=0.79)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        image, "FIELD NOTES", (x + 12, y + 21),
        font, 0.43, WHITE, 1, cv2.LINE_AA,
    )
    cv2.putText(
        image, f"{len(notes):02d}", (x + panel_width - 28, y + 21),
        font, 0.36, MUTED, 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (x + 11, y + 29), (x + panel_width - 11, y + 29),
        SUBTLE, 1, cv2.LINE_AA,
    )

    for index, (family, object_id, count, note) in enumerate(visible_notes):
        row_y = y + 35 + index * row_height
        color = _family_color(family)
        cv2.circle(image, (x + 15, row_y + 9), 3, color, -1, cv2.LINE_AA)
        heading = family[:19]
        if count > 1:
            heading += f"  x{count}"
        cv2.putText(
            image, heading, (x + 25, row_y + 12),
            font, 0.32, color, 1, cv2.LINE_AA,
        )
        cv2.putText(
            image, note[:43], (x + 25, row_y + 27),
            font, 0.34, WHITE, 1, cv2.LINE_AA,
        )
        if index < len(visible_notes) - 1:
            cv2.line(
                image, (x + 11, row_y + 33),
                (x + panel_width - 11, row_y + 33),
                (48, 57, 68), 1, cv2.LINE_AA,
            )


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
    max_labels: int = 4,
) -> np.ndarray:
    """Draw restrained detection brackets, similarity groups and observer notes."""
    output = frame.copy()

    link_count = (
        _draw_similarity_links(output, detections, similarity_threshold)
        if show_links else 0
    )

    # Keep every detection visible, but reserve ID pills for a selected subset.
    ranked = sorted(
        range(len(detections)),
        key=lambda index: (
            detections[index].confidence
            if detections[index].confidence is not None else 0.0,
            detections[index].area,
        ),
        reverse=True,
    )
    id_indices = set(ranked[:min(34, len(ranked))])

    for index, detection in enumerate(detections):
        family = detection.family.upper()
        color = PERSON_BOX if family == "PERSON" else BOX
        _draw_brackets(output, detection, color)
        if index in id_indices:
            _draw_id(output, detection, index + 1)

    if show_hud:
        _draw_header(output, detections, link_count)
        notes = _scene_notes(detections, output.shape, max_labels)
        _draw_notes_panel(output, notes)

    return output
