"""High-visibility computer-vision HUD with targeting marks and family links."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math

import cv2
import numpy as np

from .commentary import make_observation
from .detection import Detection
from .matching import compare_objects


# OpenCV uses BGR. Saturated, readable colours deliberately evoke a live
# machine-vision console instead of the washed-out pastel treatment.
INK = (8, 13, 20)
PANEL = (10, 17, 27)
PANEL_EDGE = (74, 102, 130)
WHITE = (232, 241, 248)
MUTED = (153, 176, 194)
FAINT = (63, 84, 105)
CYAN = (255, 208, 62)
ORANGE = (28, 126, 255)
GREEN = (92, 230, 126)
RED = (62, 72, 255)

PALETTE = (
    (255, 202, 56),   # cyan
    (35, 145, 255),   # orange
    (222, 76, 242),   # magenta
    (95, 226, 112),   # green
    (74, 103, 255),   # red
    (255, 150, 50),   # sky blue
    (145, 226, 240),  # pale cyan
    (185, 116, 255),  # violet
    (40, 218, 220),   # yellow
    (240, 166, 104),  # salmon
)


def _family_color(family: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(family.upper().encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _text(
    image: np.ndarray,
    value: str,
    origin: tuple[int, int],
    scale: float = 0.4,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    cv2.putText(
        image, value, origin, cv2.FONT_HERSHEY_DUPLEX,
        scale, color, thickness, cv2.LINE_AA,
    )


def _panel(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    title: str,
    accent: tuple[int, int, int] = CYAN,
    alpha: float = 0.90,
) -> tuple[int, int, int, int]:
    """Draw an angular tactical panel with a strong title rail."""
    x, y, width, height = rect
    frame_h, frame_w = image.shape[:2]
    x = max(4, min(frame_w - 8, x))
    y = max(4, min(frame_h - 8, y))
    width = max(0, min(width, frame_w - x - 4))
    height = max(0, min(height, frame_h - y - 4))
    if width < 100 or height < 38:
        return x, y, width, height

    layer = image.copy()
    cv2.rectangle(layer, (x, y), (x + width, y + height), PANEL, -1)
    cv2.addWeighted(
        layer[y:y + height + 1, x:x + width + 1], alpha,
        image[y:y + height + 1, x:x + width + 1], 1.0 - alpha,
        0,
        image[y:y + height + 1, x:x + width + 1],
    )
    cv2.rectangle(image, (x, y), (x + width, y + height), PANEL_EDGE, 1, cv2.LINE_AA)
    cv2.rectangle(image, (x, y), (x + width, y + 3), accent, -1)
    cv2.line(image, (x + 10, y + 29), (x + width - 10, y + 29), FAINT, 1)
    _text(image, title.upper(), (x + 11, y + 20), 0.40, WHITE, 1)
    return x, y, width, height


def _draw_scan_grid(image: np.ndarray) -> None:
    """A low-opacity calibration grid and perimeter scale make the CV layer legible."""
    height, width = image.shape[:2]
    grid = image.copy()
    step = max(64, min(width, height) // 7)
    for x in range(step, width, step):
        cv2.line(grid, (x, 0), (x, height), (85, 126, 151), 1, cv2.LINE_AA)
    for y in range(step, height, step):
        cv2.line(grid, (0, y), (width, y), (85, 126, 151), 1, cv2.LINE_AA)
    cv2.addWeighted(grid, 0.10, image, 0.90, 0, image)

    margin = 12
    length = max(18, min(34, width // 32))
    guide = (98, 132, 160)
    for x, y, sx, sy in (
        (margin, margin, 1, 1),
        (width - margin, margin, -1, 1),
        (margin, height - margin, 1, -1),
        (width - margin, height - margin, -1, -1),
    ):
        cv2.line(image, (x, y), (x + sx * length, y), guide, 2, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, y + sy * length), guide, 2, cv2.LINE_AA)

    for index in range(1, 21):
        x = margin + int((width - 2 * margin) * index / 21)
        tick = 9 if index % 5 == 0 else 4
        cv2.line(image, (x, margin), (x, margin + tick), guide, 1)
        cv2.line(image, (x, height - margin), (x, height - margin - tick), guide, 1)


def _draw_object_box(
    image: np.ndarray,
    detection: Detection,
    emphasize: bool,
) -> None:
    x, y, width, height = detection.bbox
    if width < 4 or height < 4:
        return
    x1, y1 = max(0, x), max(0, y)
    x2 = min(image.shape[1] - 1, x + width)
    y2 = min(image.shape[0] - 1, y + height)
    if x2 <= x1 or y2 <= y1:
        return

    color = _family_color(detection.family)
    # Solid coloured perimeter plus bright corner strokes: visible at a glance.
    perimeter = tuple(max(38, int(channel * 0.70)) for channel in color)
    cv2.rectangle(image, (x1, y1), (x2, y2), perimeter, 1, cv2.LINE_AA)

    corner = max(7, min(19, int(min(width, height) * 0.27)))
    thickness = 2 if emphasize else 1
    for px, py, sx, sy in (
        (x1, y1, 1, 1), (x2, y1, -1, 1),
        (x1, y2, 1, -1), (x2, y2, -1, -1),
    ):
        cv2.line(image, (px, py), (px + sx * corner, py),
                 color, thickness, cv2.LINE_AA)
        cv2.line(image, (px, py), (px, py + sy * corner),
                 color, thickness, cv2.LINE_AA)

    # Target centre: a small four-tick reticle rather than a large circle.
    cx, cy = detection.center
    cv2.circle(image, (cx, cy), 3 if emphasize else 2, color, 1, cv2.LINE_AA)
    if emphasize:
        cv2.line(image, (cx - 7, cy), (cx - 4, cy), color, 1, cv2.LINE_AA)
        cv2.line(image, (cx + 4, cy), (cx + 7, cy), color, 1, cv2.LINE_AA)
        cv2.line(image, (cx, cy - 7), (cx, cy - 4), color, 1, cv2.LINE_AA)
        cv2.line(image, (cx, cy + 4), (cx, cy + 7), color, 1, cv2.LINE_AA)


def _intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (
        a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0]
        or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]
    )


def _draw_object_tag(
    image: np.ndarray,
    detection: Detection,
    fallback_id: int,
    occupied: list[tuple[int, int, int, int]],
) -> bool:
    """ID + class + confidence tag with a small leader pointing to the box."""
    object_id = detection.object_id or fallback_id
    family = detection.family.upper().replace("_", " ")
    color = _family_color(family)
    confidence = (
        f" {detection.confidence:.0%}"
        if detection.confidence is not None else ""
    )
    label = f"OBJ-{object_id:03d}  {family[:15]}{confidence}"
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.37
    (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
    tag_w, tag_h = tw + 14, th + baseline + 8
    x, y, bw, bh = detection.bbox
    x = max(3, min(image.shape[1] - tag_w - 3, x))
    candidates = [
        (x, y - tag_h - 5),
        (x, y + bh + 5),
        (x + bw - tag_w, y - tag_h - 5),
        (x + bw - tag_w, y + bh + 5),
    ]

    for tx, ty in candidates:
        tx = max(3, min(image.shape[1] - tag_w - 3, tx))
        ty = max(3, min(image.shape[0] - tag_h - 3, ty))
        rect = (tx, ty, tag_w, tag_h)
        if any(_intersects(rect, other) for other in occupied):
            continue

        cv2.rectangle(image, (tx, ty), (tx + tag_w, ty + tag_h), INK, -1)
        cv2.rectangle(image, (tx, ty), (tx + tag_w, ty + tag_h), color, 1)
        cv2.rectangle(image, (tx, ty), (tx + 3, ty + tag_h), color, -1)
        text_y = ty + th + 3
        _text(image, label, (tx + 8, text_y), scale, WHITE, 1)

        # Leader connects displaced labels to the detection corner.
        anchor = (max(tx + 4, min(tx + tag_w - 4, detection.center[0])),
                  ty + tag_h if ty < y else ty)
        target = (detection.center[0], y if ty < y else y + bh)
        if math.dist(anchor, target) > 8:
            cv2.line(image, anchor, target, color, 1, cv2.LINE_AA)
        occupied.append(rect)
        return True
    return False


def _draw_similarity_links(
    image: np.ndarray,
    detections: list[Detection],
    threshold: float,
    max_links: int = 28,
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

    # Glow pass + bright core makes the relationship graph an intentional part
    # of the visual design, but keeps boxes and text readable above it.
    glow = image.copy()
    core = image.copy()
    for link_id, link in enumerate(links, start=1):
        first, second = detections[link.first], detections[link.second]
        color = _family_color(first.family)
        cv2.line(glow, first.center, second.center, color, 5, cv2.LINE_AA)
        cv2.line(core, first.center, second.center, color, 1, cv2.LINE_AA)
        for point in (first.center, second.center):
            cv2.circle(core, point, 5, color, 1, cv2.LINE_AA)
            cv2.circle(core, point, 2, color, -1, cv2.LINE_AA)
        midpoint = (
            (first.center[0] + second.center[0]) // 2,
            (first.center[1] + second.center[1]) // 2,
        )
        cv2.circle(core, midpoint, 3, INK, -1, cv2.LINE_AA)
        cv2.circle(core, midpoint, 3, color, 1, cv2.LINE_AA)

    cv2.addWeighted(glow, 0.19, image, 0.81, 0, image)
    cv2.addWeighted(core, 0.86, image, 0.14, 0, image)
    return len(links)


def _family_groups(detections: list[Detection]):
    groups: dict[str, list[Detection]] = defaultdict(list)
    for detection in detections:
        groups[detection.family.upper()].append(detection)
    return sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))


def _draw_header(
    image: np.ndarray,
    detections: list[Detection],
    families: list[tuple[str, list[Detection]]],
    link_count: int,
    profile: str,
) -> tuple[int, int, int, int]:
    width = min(300, max(252, image.shape[1] // 3))
    rect = _panel(image, (16, 16, width, 112), "WHOISU // LIVE SCENE ANALYSIS", CYAN, 0.92)
    x, y, w, h = rect
    people_count = sum(1 for item in detections if item.family.upper() == "PERSON")
    high_conf = sum(1 for item in detections if (item.confidence or 0) >= 0.70)
    _text(image, f"OBJECTS DETECTED     {len(detections):03d}", (x + 13, y + 49), 0.39, WHITE)
    _text(image, f"PEOPLE {people_count:03d}   CLASSES {len(families):02d}", (x + 13, y + 67), 0.36, MUTED)
    _text(image, f"LINKS {link_count:02d}   HIGH CONF {high_conf:02d}", (x + 13, y + 85), 0.36, MUTED)
    _text(image, f"MODE // {profile.upper()}", (x + 13, y + 102), 0.31, CYAN)
    cv2.circle(image, (x + w - 16, y + 17), 4, GREEN, -1, cv2.LINE_AA)
    cv2.circle(image, (x + w - 16, y + 17), 7, GREEN, 1, cv2.LINE_AA)
    return rect


def _draw_class_registry(
    image: np.ndarray,
    families: list[tuple[str, list[Detection]]],
    occupied: list[tuple[int, int, int, int]],
    max_rows: int = 7,
) -> tuple[int, int, int, int] | None:
    height, width = image.shape[:2]
    if width < 520 or height < 250 or not families:
        return None

    panel_w = min(256, max(214, width // 3))
    rows = families[:max_rows]
    panel_h = 43 + len(rows) * 25
    x = width - panel_w - 16
    y = 16
    rect = (x, y, panel_w, panel_h)
    if any(_intersects(rect, item) for item in occupied):
        y = 138
        rect = (x, y, panel_w, panel_h)
    px, py, pw, ph = _panel(image, rect, "CLASS DISTRIBUTION", ORANGE, 0.92)
    _text(image, "CATEGORY", (px + 12, py + 40), 0.29, MUTED)
    _text(image, "COUNT", (px + pw - 48, py + 40), 0.29, MUTED)
    max_count = max(len(items) for _, items in rows)
    for index, (family, items) in enumerate(rows):
        row_y = py + 58 + index * 25
        color = _family_color(family)
        cv2.circle(image, (px + 14, row_y - 4), 4, color, -1, cv2.LINE_AA)
        _text(image, family[:18], (px + 25, row_y), 0.32, WHITE)
        count = len(items)
        _text(image, f"{count:02d}", (px + pw - 38, row_y), 0.34, color)
        bx, by = px + 25, row_y + 7
        bar_w = pw - 76
        cv2.line(image, (bx, by), (bx + bar_w, by), FAINT, 2, cv2.LINE_AA)
        cv2.line(
            image, (bx, by),
            (bx + int(bar_w * count / max_count), by),
            color, 3, cv2.LINE_AA,
        )
    occupied.append((px, py, pw, ph))
    return px, py, pw, ph


def _make_notes(
    detections: list[Detection],
    frame_shape: tuple[int, ...],
    limit: int,
) -> list[tuple[str, int, int, str]]:
    groups: dict[str, list[tuple[int, Detection]]] = defaultdict(list)
    for index, item in enumerate(detections):
        groups[item.family.upper()].append((index, item))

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
        note = (
            "people everywhere. this place is busy."
            if family == "PERSON" and count >= 3
            else make_observation(representative, count, frame_shape)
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


def _draw_observer(
    image: np.ndarray,
    notes: list[tuple[str, int, int, str]],
    occupied: list[tuple[int, int, int, int]],
    max_rows: int = 4,
) -> tuple[int, int, int, int] | None:
    if not notes:
        return None
    height, width = image.shape[:2]
    panel_w = min(354, max(284, int(width * 0.35)))
    visible = notes[:max_rows]
    panel_h = 43 + len(visible) * 43
    x = width - panel_w - 16
    y = height - panel_h - 16
    rect = (x, y, panel_w, panel_h)
    if any(_intersects(rect, item) for item in occupied):
        x = 16
        rect = (x, y, panel_w, panel_h)
    px, py, pw, ph = _panel(image, rect, "OBSERVER // FIELD NOTES", RED, 0.93)
    _text(image, f"{len(notes):02d} SIGNALS", (px + pw - 76, py + 20), 0.29, MUTED)
    for index, (family, object_id, count, note) in enumerate(visible):
        row_y = py + 47 + index * 43
        color = _family_color(family)
        cv2.circle(image, (px + 15, row_y - 4), 4, color, -1, cv2.LINE_AA)
        title = family[:17] + (f"  x{count}" if count > 1 else "")
        _text(image, title, (px + 27, row_y), 0.34, color)
        _text(image, f"OBJ-{object_id:03d}  {note[:42]}", (px + 27, row_y + 17), 0.32, WHITE)
        if index < len(visible) - 1:
            cv2.line(image, (px + 12, row_y + 25), (px + pw - 12, row_y + 25), FAINT, 1)
    occupied.append((px, py, pw, ph))
    return px, py, pw, ph


def _draw_footer(
    image: np.ndarray,
    detections: list[Detection],
    link_count: int,
    profile: str,
) -> None:
    height, width = image.shape[:2]
    x, y, pw, ph = _panel(
        image, (16, height - 46, min(470, width - 32), 30),
        "SYSTEM STATUS", GREEN, 0.88,
    )
    if pw < 100:
        return
    people = sum(1 for item in detections if item.family.upper() == "PERSON")
    _text(
        image,
        f"PROFILE {profile.upper()}   OBJECTS {len(detections):03d}   PEOPLE {people:02d}   SIM LINKS {link_count:02d}",
        (x + 12, y + 21), 0.29, MUTED,
    )


def render_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    show_hud: bool = True,
    max_labels: int = 8,
    max_visible_boxes: int = 90,
    profile: str = "FAST",
) -> np.ndarray:
    """Render a bold machine-vision layer while keeping the photo recognizable."""
    output = frame.copy()
    families = _family_groups(detections)

    ranked = sorted(
        range(len(detections)),
        key=lambda index: (
            detections[index].confidence
            if detections[index].confidence is not None else 0.0,
            math.sqrt(max(detections[index].area, 1.0)),
        ),
        reverse=True,
    )
    visible_indices = ranked[:max_visible_boxes]
    visible_detections = [detections[index] for index in visible_indices]

    _draw_scan_grid(output)
    link_count = (
        _draw_similarity_links(output, visible_detections, similarity_threshold)
        if show_links else 0
    )

    # Bold boxes across the scene, with the top detections receiving full reticles.
    for rank, index in enumerate(visible_indices):
        _draw_object_box(
            output,
            detections[index],
            emphasize=rank < min(28, len(visible_indices)),
        )

    occupied: list[tuple[int, int, int, int]] = []
    if show_hud:
        occupied.append(_draw_header(output, detections, families, link_count, profile))
        _draw_class_registry(output, families, occupied)
        notes = _make_notes(detections, output.shape, max_labels)
        _draw_observer(output, notes, occupied, max_rows=4)

    # More labels than the previous pass, but every tag is collision-checked.
    labelled = 0
    label_limit = min(42, len(ranked))
    for index in ranked[:label_limit]:
        if _draw_object_tag(output, detections[index], index + 1, occupied):
            labelled += 1

    if show_hud:
        _draw_footer(output, detections, link_count, profile)
        # A vertical confidence/coverage meter adds a machine-vision instrument
        # motif without obscuring the main subject.
        height, width = output.shape[:2]
        meter_x = width - 18
        meter_top, meter_bottom = 160, max(180, height - 74)
        if meter_bottom > meter_top + 12:
            cv2.line(output, (meter_x, meter_top), (meter_x, meter_bottom), FAINT, 2)
            total = max(1, len(detections))
            for index in range(5):
                y = meter_bottom - int((meter_bottom - meter_top) * index / 4)
                cv2.line(output, (meter_x - 5, y), (meter_x + 2, y), CYAN, 1)
            fill = int((meter_bottom - meter_top) * min(1.0, labelled / total))
            cv2.line(
                output, (meter_x, meter_bottom),
                (meter_x, meter_bottom - fill), ORANGE, 3, cv2.LINE_AA,
            )
            _text(output, "CV", (meter_x - 7, meter_top - 7), 0.27, CYAN)
    _draw_frame_guides(output)
    return output
