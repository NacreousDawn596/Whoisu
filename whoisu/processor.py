"""Image and sequential video processing with cached frame detections."""
from __future__ import annotations

from pathlib import Path

import cv2

from .detection import extract_objects
from .flow import OpticalFlowPropagator
from .overlay import render_overlay
from .tracking import CentroidTracker
from .yolo import YOLOONNXDetector
from .open_vocabulary import GroundingDINODetector
from .yolo_world import YOLOWorldDetector


def _build_detector(
    backend: str,
    model_path: str | Path | None,
    min_area: float,
    max_detections: int,
    confidence_threshold: float,
    prompt_file: str | Path | None = None,
    text_threshold: float = 0.20,
    prompt_batch_size: int = 64,
    scan_profile: str = "fast",
):
    if backend == "shapes":
        if model_path is not None or prompt_file is not None:
            raise ValueError("--model and --prompts-file are not used by the shapes backend")
        return lambda frame: extract_objects(frame, min_area, max_detections)

    if backend == "yolo":
        if model_path is None:
            raise ValueError("--backend yolo requires --model path/to/model.onnx")
        if prompt_file is not None:
            raise ValueError("--prompts-file is only valid with --backend grounding-dino")
        detector = YOLOONNXDetector(
            model_path,
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
        )
        return detector.detect

    if backend == "yolo-world":
        detector = YOLOWorldDetector(
            model_id=model_path,
            prompt_file=prompt_file,
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
            scan_profile=scan_profile,
        )
        return detector.detect

    if backend == "grounding-dino":
        detector = GroundingDINODetector(
            model_id=str(model_path or "IDEA-Research/grounding-dino-tiny"),
            prompt_file=prompt_file,
            box_threshold=confidence_threshold,
            text_threshold=text_threshold,
            max_detections=max_detections,
            prompt_batch_size=prompt_batch_size,
            scan_profile=scan_profile,
        )
        return detector.detect

    raise ValueError(f"Unknown detection backend: {backend}")


def _build_options(
    min_area: float,
    max_detections: int,
    confidence_threshold: float,
    prompt_file: str | Path | None,
    text_threshold: float,
    prompt_batch_size: int,
    scan_profile: str,
) -> dict:
    return {
        "min_area": min_area,
        "max_detections": max_detections,
        "confidence_threshold": confidence_threshold,
        "prompt_file": prompt_file,
        "text_threshold": text_threshold,
        "prompt_batch_size": prompt_batch_size,
        "scan_profile": scan_profile,
    }


def process_image(
    source: str | Path,
    destination: str | Path,
    min_area: float = 180.0,
    max_detections: int = 80,
    similarity_threshold: float = 0.22,
    show_links: bool = True,
    backend: str = "shapes",
    model_path: str | Path | None = None,
    confidence_threshold: float = 0.25,
    prompt_file: str | Path | None = None,
    text_threshold: float = 0.20,
    prompt_batch_size: int = 64,
    scan_profile: str = "fast",
) -> int:
    frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read image: {source}")

    detect = _build_detector(
        backend, model_path, min_area, max_detections, confidence_threshold,
        prompt_file, text_threshold, prompt_batch_size, scan_profile,
    )
    detections = detect(frame)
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
    backend: str = "shapes",
    model_path: str | Path | None = None,
    confidence_threshold: float = 0.25,
    prompt_file: str | Path | None = None,
    text_threshold: float = 0.20,
    prompt_batch_size: int = 64,
    scan_profile: str = "fast",
    detect_every: int = 3,
) -> int:
    """Process a video/camera stream, propagating boxes between model scans.

    The semantic detector runs every `detect_every` frames. Lucas–Kanade optical
    flow shifts existing boxes on skipped frames, avoiding a full Grounding DINO
    vocabulary sweep on every video frame.
    """
    if detect_every < 1:
        raise ValueError("--detect-every must be at least 1")

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Could not open video source: {source}")

    detect = _build_detector(
        backend, model_path, min_area, max_detections, confidence_threshold,
        prompt_file, text_threshold, prompt_batch_size, scan_profile,
    )
    writer = None
    frame_count = 0
    tracker = CentroidTracker(max_distance=90.0 * detect_every)
    flow = OpticalFlowPropagator(max_lost_frames=detect_every - 1)
    previous_gray = None
    detections = []

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1:
            fps = 25.0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            run_detector = (
                previous_gray is None
                or frame_count % detect_every == 0
                or not detections
            )

            if run_detector:
                detections = detect(frame)
                flow.reset()
            else:
                detections = flow.propagate(previous_gray, gray, detections)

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
                cv2.imshow("WHOISU // SCENE OBSERVER", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            previous_gray = gray
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()

    return frame_count
