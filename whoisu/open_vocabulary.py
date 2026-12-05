"""Prompt-driven open-vocabulary detection with Grounding DINO.

Unlike the COCO YOLO backend, this detector can be asked to look for user-chosen
categories such as panels, billboards, displays, kiosks, posters, or odd objects.
It still depends on the prompt vocabulary: it is not an unlimited object oracle.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

import cv2
import numpy as np

from .detection import Detection


DEFAULT_PROMPTS = [
    "person", "car", "bus", "truck", "bicycle", "motorcycle",
    "traffic light", "traffic sign", "street sign", "billboard",
    "advertising panel", "digital display", "screen", "poster",
    "shop sign", "information board", "window", "glass facade",
    "door", "storefront", "kiosk", "awning", "security camera",
    "street lamp", "bench", "trash can", "planter", "bollard",
    "fire hydrant", "backpack", "handbag", "suitcase", "umbrella",
    "sculpture", "statue", "flag", "antenna", "vending machine",
    "bus stop shelter", "street barrier", "fence", "flower pot",
    "speaker", "electrical control panel", "wall-mounted panel",
    "building entrance", "street furniture",
]


ALIASES = {
    "advertising panel": "BILLBOARD",
    "billboard": "BILLBOARD",
    "digital display": "DISPLAY",
    "display": "DISPLAY",
    "screen": "DISPLAY",
    "shop sign": "SIGN",
    "street sign": "SIGN",
    "traffic sign": "SIGN",
    "sign": "SIGN",
    "information board": "DISPLAY BOARD",
    "poster": "POSTER",
    "electrical control panel": "PANEL",
    "wall-mounted panel": "PANEL",
    "panel": "PANEL",
}


def normalize_label(label: str) -> str:
    normalized = re.sub(r"\s+", " ", label.strip().lower())
    return ALIASES.get(normalized, normalized.upper())


def load_prompts(prompt_file: str | Path | None = None) -> list[str]:
    if prompt_file is None:
        return DEFAULT_PROMPTS.copy()
    path = Path(prompt_file)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    prompts = [
        line.split("#", 1)[0].strip().lower()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    prompts = [item for item in prompts if item]
    if not prompts:
        raise ValueError(f"Prompt file contains no prompts: {path}")
    return prompts


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


class GroundingDINODetector:
    """Text-conditioned open-vocabulary object detector."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        prompt_file: str | Path | None = None,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        max_detections: int = 60,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )
        except ImportError as error:
            raise RuntimeError(
                "Open-vocabulary mode needs PyTorch and Transformers. "
                "Install requirements-open-vocabulary.txt; see README.md."
            ) from error

        self.torch = torch
        self.prompts = load_prompts(prompt_file)
        self.prompt_text = " . ".join(self.prompts) + " ."
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_detections = max_detections

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        from PIL import Image

        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        inputs = self.processor(
            images=image,
            text=self.prompt_text,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with self.torch.inference_mode():
            outputs = self.model(**inputs)

        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(height, width)],
        )[0]

        labels = result.get("text_labels")
        if labels is None:
            labels = result.get("labels")
        if labels is None:
            raise RuntimeError(
                "Grounding DINO did not return text labels. "
                "Please update transformers to a recent version."
            )

        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        candidates: list[Detection] = []

        for box, score, raw_label in zip(boxes, scores, labels):
            label = str(raw_label)
            x1, y1, x2, y2 = [int(round(float(value))) for value in box]
            x1, y1 = max(0, min(width - 1, x1)), max(0, min(height - 1, y1))
            x2, y2 = max(0, min(width, x2)), max(0, min(height, y2))
            box_width, box_height = x2 - x1, y2 - y1
            if box_width < 6 or box_height < 6:
                continue

            contour = np.array(
                [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]],
                dtype=np.int32,
            )
            candidates.append(
                Detection(
                    contour=contour,
                    bbox=(x1, y1, box_width, box_height),
                    center=(x1 + box_width // 2, y1 + box_height // 2),
                    area=float(box_width * box_height),
                    family=normalize_label(label),
                    confidence=float(score),
                )
            )

        # Grounding DINO can return overlapping boxes for prompt synonyms.
        # Suppress overlaps within the normalized class, preserving different
        # overlapping objects such as a person carrying a backpack.
        grouped: dict[str, list[Detection]] = defaultdict(list)
        for detection in candidates:
            grouped[detection.family].append(detection)

        kept: list[Detection] = []
        for group in grouped.values():
            group.sort(key=lambda item: item.confidence or 0.0, reverse=True)
            selected: list[Detection] = []
            for candidate in group:
                if any(_box_iou(candidate.bbox, other.bbox) >= 0.58
                       for other in selected):
                    continue
                selected.append(candidate)
            kept.extend(selected)

        kept.sort(key=lambda item: item.confidence or 0.0, reverse=True)
        return kept[:self.max_detections]
