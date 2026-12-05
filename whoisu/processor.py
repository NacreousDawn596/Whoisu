"""Image and sequential video processing."""

from __future__ import annotations

from pathlib import Path

import cv2

from .detection import extract_objects
from .overlay import render_overlay
from .tracking import CentroidTracker


def process_image(
    source: str | Path,
    destination: str | Path,
    min_area: float = 180.0,
    max_detections: int = 80,
    similarity_threshold: float = 0.22,
    show_links: bool = True,
) -> int:
    frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read image: {source}")

    detections = extract_objects(frame, min_area, max_detections)
    for object_id, detection in enumerate(detections, start=1):
        detection.object_id = object_id
    annotated = render_overlay(frame, detections, similarity_threshold, show_links)

    output_path = Path(destination)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not write output image: {output_path}")
    return len(detections)


def process_stream(
    source: int | str,
    destination: str | Path | None = None,
    min_area: float = 180.0,
    max_detections: int = 80,
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    preview: bool = True,
) -> int:
    """Process a video file or camera index one frame at a time."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Could not open video source: {source}")

    writer = None
    frame_count = 0
    tracker = CentroidTracker()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1:
            fps = 25.0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            detections = extract_objects(frame, min_area, max_detections)
            tracker.update(detections)
            annotated = render_overlay(
                frame, detections, similarity_threshold, show_links
            )

            if destination is not None:
                if writer is None:
                    output_path = Path(destination)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    height, width = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(output_path), fourcc, fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise OSError(f"Could not create video: {output_path}")
                writer.write(annotated)

            if preview:
                cv2.imshow("WHOISU // VISION", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()

    return frame_count
