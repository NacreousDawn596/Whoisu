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

        try:
            import os
            import torch
            cpu_count = os.cpu_count() or 4
            threads = int(os.environ.get(
                "WHOISU_TORCH_THREADS", str(min(8, max(1, cpu_count // 2)))
            ))
            torch.set_num_threads(max(1, threads))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            if torch.cuda.is_available():
                self.device = "0"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        except ImportError:
            self.device = "cpu"

        started = time.perf_counter()
        self.model = YOLOWorld(str(model_id or self.DEFAULT_MODEL), verbose=False)
        # YOLO-World computes/caches text embeddings here. The vocabulary is
        # not re-encoded for every image or every video frame.
        self.model.set_classes(self.prompts)
        self.load_seconds = time.perf_counter() - started
        self.last_passes = 0
        self.last_detect_seconds = 0.0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        detect_started = time.perf_counter()
        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            verbose=False,
            device=self.device,
        )
        self.last_passes = 1
        self.last_detect_seconds = time.perf_counter() - detect_started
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

        # Different prompt synonyms can describe the same physical object.
        # Collapse overlapping boxes within a normalized family before the HUD
        # counts occurrences, but keep boxes of different families independent.
        detections.sort(
            key=lambda item: item.confidence if item.confidence is not None else 0.0,
            reverse=True,
        )
        kept: list[Detection] = []
        for candidate in detections:
            cx, cy, cw, ch = candidate.bbox
            duplicate = False
            for other in kept:
                if candidate.family != other.family:
                    continue
                ox, oy, ow, oh = other.bbox
                ix1, iy1 = max(cx, ox), max(cy, oy)
                ix2, iy2 = min(cx + cw, ox + ow), min(cy + ch, oy + oh)
                intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = cw * ch + ow * oh - intersection
                if union and intersection / union >= 0.62:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
            if len(kept) >= self.max_detections:
                break
        return kept
