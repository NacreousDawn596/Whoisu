"""A cleaner scene-observer HUD: quiet boxes, compact stats, and field notes."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from .commentary import make_observation
from .detection import Detection
from .matching import compare_objects


RED = (48, 62, 245)       # BGR
SOFT_RED = (72, 82, 184)
INK = (13, 17, 22)
PANEL = (18, 23, 29)
WHITE = (235, 238, 240)
MUTED = (155, 166, 176)
HAIRLINE = (60, 70, 82)


def _blend_panel(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    alpha: float = 0.84,
) -> None:
    layer = image.copy()
    cv2.rectangle(layer, (x, y), (x + width, y + height), PANEL, -1)
    cv2.addWeighted(layer, alpha, image, 1.0 - alpha, 0, image)
    cv2.rectangle(image, (x, y), (x + width, y + height), HAIRLINE, 1)
    cv2.rectangle(image, (x, y), (x + 3, y + height), RED, -1)


def _draw_corner_box(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int] = RED,
) -> None:
    x, y, width, height = box
    length = max(5, min(17, min(width, height) // 3))
    thickness = 1 if min(width, height) < 40 else 2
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


def _draw_id_tag(image: np.ndarray, detection: Detection, fallback_id: int) -> None:
    x, y, _, _ = detection.bbox
    object_id = detection.object_id or fallback_id
    text = f"#{object_id:03d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.38
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, 1)
    tag_width = text_width + 8
    tag_height = text_height + baseline + 5
    tag_x = max(2, min(image.shape[1] - tag_width - 2, x))
    tag_y = max(2, y - tag_height - 2)

    cv2.rectangle(
        image, (tag_x, tag_y), (tag_x + tag_width, tag_y + tag_height),
        INK, -1,
    )
    cv2.rectangle(
        image, (tag_x, tag_y), (tag_x + tag_width, tag_y + tag_height),
        SOFT_RED, 1,
    )
    cv2.putText(
        image, text, (tag_x + 4, tag_y + text_height + 2),
        font, scale, WHITE, 1, cv2.LINE_AA,
    )


def _sparse_links(detections: list[Detection], threshold: float):
    """Keep one strong link per object; never cover the scene in spaghetti."""
    candidates = sorted(
        compare_objects(detections, threshold),
        key=lambda link: link.score,
        reverse=True,
    )
    chosen = []
    linked: set[int] = set()
    for link in candidates:
        if link.first in linked or link.second in linked:
            continue
        chosen.append(link)
        linked.update((link.first, link.second))
    return chosen


def _wrap_text(
    text: str,
    max_width: int,
    font: int,
    scale: float,
    thickness: int,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if current and width > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines[:2]


def _scene_notes(
    detections: list[Detection],
    frame_shape: tuple[int, ...],
    max_notes: int,
) -> list[tuple[int, str, str]]:
    grouped: dict[str, list[tuple[int, Detection]]] = defaultdict(list)
    for index, detection in enumerate(detections):
        grouped[detection.family].append((index, detection))

    notes = []
    for family, items in grouped.items():
        representative_index, representative = max(
            items,
            key=lambda pair: (
                pair[1].confidence or 0.0,
                pair[1].area,
            ),
        )
        object_id = representative.object_id or representative_index + 1
        if family == "PERSON" and len(items) >= 3:
            note = (
                "a whole little crowd down there."
                if len(items) < 8
                else "people everywhere. this place is busy."
            )
        else:
            note = make_observation(
                representative,
                occurrence_count=len(items),
                frame_shape=frame_shape,
            )
        notes.append((
            1 if family == "PERSON" else 0,
            len(items),
            object_id,
            note,
            representative.confidence or 0.0,
        ))

    # Always surface the people summary first, then a mix of repeated classes
    # and singletons, favouring confidence for the remaining slots.
    notes.sort(
        key=lambda item: (
            item[0],
            1 if item[1] > 1 else 0,
            item[4],
            item[1],
        ),
        reverse=True,
    )
    return [
        (object_id, note, str(count))
        for _, count, object_id, note, _ in notes[:max_notes]
    ]


def _draw_header(
    image: np.ndarray,
    detections: list[Detection],
    unique_count: int,
    repeated_count: int,
) -> None:
    people_count = sum(1 for item in detections if item.family == "PERSON")
    x, y, width, height = 14, 14, 250, 101
    _blend_panel(image, x, y, width, height, alpha=0.88)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        image, "WHOISU", (x + 14, y + 25),
        font, 0.64, WHITE, 1, cv2.LINE_AA,
    )
    cv2.putText(
        image, "/ SCENE OBSERVER", (x + 95, y + 25),
        font, 0.42, RED, 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (x + 12, y + 34), (x + width - 12, y + 34),
        HAIRLINE, 1, cv2.LINE_AA,
    )

    stats = (
        f"OBJECTS  {len(detections):03d}",
        f"PEOPLE   {people_count:03d}",
        f"SINGLES  {unique_count:02d}     GROUPS  {repeated_count:02d}",
    )
    for index, value in enumerate(stats):
        cv2.putText(
            image, value, (x + 14, y + 54 + index * 17),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40,
            WHITE if index == 0 else MUTED, 1, cv2.LINE_AA,
        )
    cv2.circle(image, (x + width - 17, y + 18), 3, (80, 210, 120), -1, cv2.LINE_AA)


def _draw_notes_panel(
    image: np.ndarray,
    notes: list[tuple[int, str, str]],
) -> None:
    if not notes:
        return
    height, width = image.shape[:2]
    panel_width = min(348, max(238, int(width * 0.34)))
    x = max(10, width - panel_width - 14)
    y = 14
    row_height = 43
    panel_height = 43 + len(notes) * row_height + 8
    if y + panel_height > height - 8:
        panel_height = max(92, height - y - 12)
    _blend_panel(image, x, y, panel_width, panel_height, alpha=0.89)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        image, "THINGS I NOTICED", (x + 14, y + 23),
        font, 0.47, RED, 1, cv2.LINE_AA,
    )
    cv2.putText(
        image, f"{len(notes):02d} NOTES", (x + panel_width - 78, y + 23),
        font, 0.34, MUTED, 1, cv2.LINE_AA,
    )
    cv2.line(
        image, (x + 12, y + 32), (x + panel_width - 12, y + 32),
        HAIRLINE, 1, cv2.LINE_AA,
    )

    for index, (object_id, note, count) in enumerate(notes):
        row_y = y + 48 + index * row_height
        if row_y + 31 > y + panel_height:
            break
        cv2.putText(
            image, f"#{object_id:03d}", (x + 14, row_y + 11),
            font, 0.34, RED, 1, cv2.LINE_AA,
        )
        if count != "1":
            cv2.putText(
                image, f"x{count}", (x + panel_width - 32, row_y + 11),
                font, 0.34, MUTED, 1, cv2.LINE_AA,
            )
        lines = _wrap_text(
            note,
            max_width=panel_width - 76,
            font=font,
            scale=0.39,
            thickness=1,
        )
        for line_index, line in enumerate(lines):
            cv2.putText(
                image, line,
                (x + 68, row_y + 10 + line_index * 13),
                font, 0.39, WHITE, 1, cv2.LINE_AA,
            )
        if index < len(notes) - 1:
            cv2.line(
                image, (x + 12, row_y + 34),
                (x + panel_width - 12, row_y + 34),
                (38, 46, 55), 1, cv2.LINE_AA,
            )


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
    max_labels: int = 6,
) -> np.ndarray:
    """Draw quiet detection brackets and a compact field-notes panel."""
    output = frame.copy()
    grouped: dict[str, int] = defaultdict(int)
    for detection in detections:
        grouped[detection.family] += 1
    unique_count = sum(1 for count in grouped.values() if count == 1)
    repeated_count = sum(1 for count in grouped.values() if count > 1)

    if show_links:
        for link in _sparse_links(detections, similarity_threshold):
            start = detections[link.first].center
            end = detections[link.second].center
            cv2.line(output, start, end, (35, 45, 95), 1, cv2.LINE_AA)

    for index, detection in enumerate(detections, start=1):
        _draw_corner_box(output, detection.bbox)
        _draw_id_tag(output, detection, index)

    if show_hud:
        _draw_header(output, detections, unique_count, repeated_count)
        notes = _scene_notes(detections, output.shape, max_labels)
        _draw_notes_panel(output, notes)

    return output
