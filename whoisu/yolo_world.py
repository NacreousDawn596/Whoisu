"""Fast open-vocabulary detection using Ultralytics YOLO-World.

Unlike Grounding DINO, YOLO-World encodes the selected text vocabulary once
when the detector is initialized, then performs a single detector forward pass
per image. This makes it the preferred interactive/CPU-friendly backend.
"""
from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np

from .detection import Detection
from .open_vocabulary import load_prompts, normalize_label, select_profile_prompts


ESSENTIAL_PROMPTS = (
    "person",
    "pedestrian",
    "car",
    "bus",
    "bicycle",
    "traffic light",
    "billboard",
    "digital display",
    "window",
    "door",
    "sign",
    "panel",
)


def prepare_world_prompts(
    prompt_file: str | Path | None,
    profile: str,
) -> list[str]:
    """Select a broad but bounded list and guarantee common scene categories."""
    source = load_prompts(prompt_file)
    selected = select_profile_prompts(source, profile)
    # Essential classes go first so profile sampling never drops people/traffic.
    combined = list(ESSENTIAL_PROMPTS) + selected
    result: list[str] = []
    seen: set[str] = set()
    for prompt in combined:
        key = prompt.casefold().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(prompt)
    return result


class YOLOWorldDetector:
    """One-pass promptable detector with an offline, cached text vocabulary."""

    DEFAULT_MODEL = "yolov8s-worldv2.pt"

    def __init__(
        self,
        model_id: str | Path | None = None,
        prompt_file: str | Path | None = None,
        confidence_threshold: float = 0.18,
        max_detections: int = 120,
        scan_profile: str = "fast",
        image_size: int | None = None,
        iou_threshold: float = 0.50,
    ) -> None:
        try:
            from ultralytics import YOLOWorld
        except ImportError as error:
            raise RuntimeError(
                "YOLO-World needs Ultralytics. Install it with "
                "pip install -r requirements-yolo-world.txt; see README.md."
            ) from error

        self.prompts = prepare_world_prompts(prompt_file, scan_profile)
        if not self.prompts:
            raise ValueError("No prompts available for YOLO-World.")

        self.scan_profile = scan_profile
        self.max_detections = max_detections
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        profile_sizes = {"fast": 512, "balanced": 640, "deep": 768}
        self.image_size = image_size or profile_sizes[scan_profile]

        started = time.perf_counter()
        self.model = YOLOWorld(str(model_id or self.DEFAULT_MODEL), verbose=False)
        # YOLO-World computes/caches text embeddings here. The vocabulary is
        # not re-encoded for every image or every video frame.
        self.model.set_classes(self.prompts)
        self.load_seconds = time.perf_counter() - started

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            verbose=False,
            device="0" if self._cuda_available() else "cpu",
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)

        height, width = frame.shape[:2]
        detections: list[Detection] = []
        for coords, confidence, class_id in zip(xyxy, confidences, class_ids):
            x1, y1, x2, y2 = np.rint(coords).astype(int).tolist()
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))
            box_width, box_height = x2 - x1, y2 - y1
            if box_width < 4 or box_height < 4:
                continue

            prompt = (
                self.prompts[class_id]
                if 0 <= class_id < len(self.prompts)
                else str(class_id)
            )
            family = normalize_label(prompt)
            contour = np.array(
                [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]],
                dtype=np.int32,
            )
            detections.append(
                Detection(
                    contour=contour,
                    bbox=(x1, y1, box_width, box_height),
                    center=(x1 + box_width // 2, y1 + box_height // 2),
                    area=float(box_width * box_height),
                    family=family,
                    confidence=float(confidence),
                )
            )

        detections.sort(
            key=lambda item: item.confidence if item.confidence is not None else 0.0,
            reverse=True,
        )
        return detections[:self.max_detections]

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except ImportError:
            return False
