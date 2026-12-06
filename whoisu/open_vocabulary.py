"""Prompt-driven open-vocabulary detection with a dedicated people pass.

Grounding DINO is text-conditioned: it only searches for categories included in
its prompts. Long vocabularies are split into shorter captions so that rare
terms are not silently lost to the tokenizer's sequence-length limit.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import time

import cv2
import numpy as np

from .detection import Detection


PERSON_PROMPTS = [
    "person",
    "pedestrian",
    "person standing",
    "people walking",
    "group of people",
    "crowd of people",
]

DEFAULT_PROMPTS = [
    "car", "bus", "truck", "bicycle", "motorcycle", "taxi", "van",
    "delivery truck", "emergency vehicle", "police car", "scooter",
    "pedestrian crossing", "traffic light", "traffic sign", "street sign",
    "billboard", "advertising panel", "digital display", "LED screen",
    "poster", "shop sign", "information board", "menu board", "banner",
    "window", "glass facade", "door", "storefront", "shop entrance",
    "kiosk", "awning", "canopy", "security camera", "surveillance camera",
    "street lamp", "bench", "trash can", "planter", "bollard",
    "fire hydrant", "backpack", "handbag", "suitcase", "umbrella",
    "sculpture", "statue", "flag", "antenna", "vending machine",
    "bus stop shelter", "street barrier", "fence", "flower pot",
    "speaker", "electrical control panel", "wall-mounted panel",
    "building entrance", "street furniture",
]

# Longer keys are checked first so a compound description is mapped to its
# most specific stable family before shorter words such as "camera" or "sign".
ALIASES = {
    "air conditioning unit": "AIR CONDITIONER",
    "air conditioner": "AIR CONDITIONER",
    "security camera": "CAMERA",
    "surveillance camera": "CAMERA",
    "traffic camera": "CAMERA",
    "camera": "CAMERA",
    "utility pole": "POLE",
    "street pole": "POLE",
    "light pole": "POLE",
    "lamp post": "POLE",
    "pole": "POLE",
    "advertising panel": "BILLBOARD",
    "advertisement board": "BILLBOARD",
    "billboard": "BILLBOARD",
    "digital information screen": "DISPLAY",
    "digital display": "DISPLAY",
    "led screen": "DISPLAY",
    "information screen": "DISPLAY",
    "screen": "DISPLAY",
    "display": "DISPLAY",
    "information board": "DISPLAY BOARD",
    "menu board": "DISPLAY BOARD",
    "shop sign": "SIGN",
    "street sign": "SIGN",
    "traffic sign": "SIGN",
    "signboard": "SIGN",
    "sign": "SIGN",
    "poster": "POSTER",
    "electrical control panel": "PANEL",
    "wall-mounted panel": "PANEL",
    "control panel": "PANEL",
    "electrical panel": "PANEL",
    "panel": "PANEL",
    "person walking": "PERSON",
    "person standing": "PERSON",
    "person sitting": "PERSON",
    "person in the distance": "PERSON",
    "adult person": "PERSON",
    "walking person": "PERSON",
    "standing person": "PERSON",
    "seated person": "PERSON",
    "group of pedestrians": "PERSON",
    "pedestrian group": "PERSON",
    "group of people": "PERSON",
    "crowd of pedestrians": "PERSON",
    "crowd of people": "PERSON",
    "pedestrian": "PERSON",
    "people walking": "PERSON",
    "human figure": "PERSON",
    "human": "PERSON",
    "person": "PERSON",
    "people": "PERSON",
    "car": "CAR",
    "automobile": "CAR",
    "vehicle": "VEHICLE",
    "bus": "BUS",
    "bicycle": "BICYCLE",
    "motorcycle": "MOTORCYCLE",
    "decorative ornament": "ORNAMENT",
    "ornament": "ORNAMENT",
    "public address speaker": "SPEAKER",
    "speaker": "SPEAKER",
    "junction information kiosk": "KIOSK",
    "information kiosk": "KIOSK",
    "kiosk": "KIOSK",
    "vending machine": "VENDING MACHINE",
    "junction box": "UTILITY BOX",
    "electrical cabinet": "UTILITY CABINET",
    "utility cabinet": "UTILITY CABINET",
    "utility box": "UTILITY BOX",
    "manhole cover": "MANHOLE COVER",
    "drain cover": "DRAIN COVER",
    "sculpture": "SCULPTURE",
    "statue": "SCULPTURE",
    "window": "WINDOW",
    "door": "DOOR",
}


def normalize_label(label: str) -> str:
    """Map model text spans and synonyms to a compact display family."""
    normalized = re.sub(r"[^a-z0-9 ]+", " ", label.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for phrase in sorted(ALIASES, key=len, reverse=True):
        if phrase in normalized:
            return ALIASES[phrase]
    return normalized.upper() or "MYSTERY OBJECT"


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
    prompts = list(dict.fromkeys(item for item in prompts if item))
    if not prompts:
        raise ValueError(f"Prompt file contains no prompts: {path}")
    return prompts


PROFILE_LIMITS = {"fast": 36, "balanced": 128, "deep": None}

CORE_SCENE_PROMPTS = (
    "person", "pedestrian", "car", "bus", "bicycle",
    "traffic light", "billboard", "digital display", "window",
    "door", "sign", "panel",
)


def select_profile_prompts(prompts: list[str], profile: str) -> list[str]:
    """Select a broad, evenly distributed vocabulary for the requested speed."""
    if profile not in PROFILE_LIMITS:
        raise ValueError(
            f"Unknown scan profile {profile!r}; choose fast, balanced, or deep."
        )
    limit = PROFILE_LIMITS[profile]
    if limit is None or len(prompts) <= limit:
        return prompts.copy()
    indices = np.linspace(0, len(prompts) - 1, num=limit, dtype=int)
    return [prompts[int(index)] for index in np.unique(indices)]


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


class GroundingDINODetector:
    """Text-conditioned detector with dedicated high-recall people detection."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        prompt_file: str | Path | None = None,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        max_detections: int = 100,
        prompt_batch_size: int = 64,
        detect_people: bool = True,
        scan_profile: str = "fast",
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

        if prompt_batch_size < 4:
            raise ValueError("prompt_batch_size must be at least 4")

        self.torch = torch
        self.all_prompts = load_prompts(prompt_file)
        self.scan_profile = scan_profile
        selected = select_profile_prompts(self.all_prompts, scan_profile)
        self.prompts = list(dict.fromkeys((*CORE_SCENE_PROMPTS, *selected)))
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.person_box_threshold = min(box_threshold, 0.18)
        self.person_text_threshold = min(text_threshold, 0.15)
        self.max_detections = max_detections
        self.prompt_batch_size = prompt_batch_size
        # Fast mode includes person/pedestrian in its single main pass. Avoid
        # the two extra crop forwards unless the user chooses a wider scan.
        self.detect_people = detect_people and scan_profile != "fast"

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id)
        image_sizes = {
            "fast": {"shortest_edge": 512, "longest_edge": 768},
            "balanced": {"shortest_edge": 640, "longest_edge": 1024},
            "deep": {"shortest_edge": 800, "longest_edge": 1333},
        }
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is not None:
            image_processor.size = image_sizes[scan_profile]
        self.prompt_batches = self._make_prompt_batches(self.prompts)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        if self.device.type == "cpu":
            import os
            cpu_count = os.cpu_count() or 4
            threads = int(os.environ.get(
                "WHOISU_TORCH_THREADS", str(min(8, max(1, cpu_count // 2)))
            ))
            threads = max(1, threads)
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                # PyTorch only permits setting inter-op threads before parallel
                # work starts; an embedding application may have initialized it.
                pass
        self.load_seconds = time.perf_counter() - started
        self.last_detect_seconds = 0.0
        self.last_passes = 0

    def _make_prompt_batches(self, prompts: list[str]) -> list[list[str]]:
        """Pack prompts under both a phrase-count and tokenizer token budget."""
        batches: list[list[str]] = []
        current: list[str] = []
        token_count = 0
        tokenizer = self.processor.tokenizer

        for phrase in prompts:
            encoded = tokenizer(phrase, add_special_tokens=False)
            phrase_tokens = len(encoded["input_ids"]) + 1  # separator token
            if current and (
                len(current) >= self.prompt_batch_size
                or token_count + phrase_tokens > 220
            ):
                batches.append(current)
                current = []
                token_count = 0
            current.append(phrase)
            token_count += phrase_tokens

        if current:
            batches.append(current)
        return batches

    def _infer(
        self,
        image_rgb: np.ndarray,
        prompts: list[str],
        box_threshold: float,
        text_threshold: float,
        offset: tuple[int, int] = (0, 0),
    ) -> list[Detection]:
        from PIL import Image

        height, width = image_rgb.shape[:2]
        image = Image.fromarray(image_rgb)
        self.last_passes += 1
        inputs = self.processor(
            images=image,
            text=[prompts],
            return_tensors="pt",
        )
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        if self.device.type == "cuda":
            autocast = self.torch.autocast(device_type="cuda", dtype=self.torch.float16)
        else:
            from contextlib import nullcontext
            autocast = nullcontext()

        with self.torch.inference_mode(), autocast:
            outputs = self.model(**inputs)

        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
        )[0]

        labels = result.get("text_labels")
        if labels is None:
            raise RuntimeError(
                "Grounding DINO did not return text_labels. "
                "Use a recent Transformers version."
            )

        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        detections: list[Detection] = []
        offset_x, offset_y = offset

        for box, score, raw_label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = [int(round(float(value))) for value in box]
            x1, y1 = max(0, min(width - 1, x1)), max(0, min(height - 1, y1))
            x2, y2 = max(0, min(width, x2)), max(0, min(height, y2))
            box_width, box_height = x2 - x1, y2 - y1
            if box_width < 5 or box_height < 5:
                continue

            x1 += offset_x
            x2 += offset_x
            y1 += offset_y
            y2 += offset_y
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
                    family=normalize_label(str(raw_label)),
                    confidence=float(score),
                )
            )
        return detections

    def _person_pass(self, frame: np.ndarray) -> list[Detection]:
        """Find pedestrians in two enlarged lower-frame crops.

        The previous implementation also ran a full-frame person pass. For
        street scenes this duplicated much of the crop work. Fast mode skips
        this method and includes person prompts in the main scan; balanced and
        deep modes use two overlapping lower crops. Deep adds a full-frame pass.
        """
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        top = int(height * 0.38)
        lower = rgb[top:, :, :]

        if lower.shape[0] < 96 or width < 160:
            return self._infer(
                rgb,
                PERSON_PROMPTS,
                self.person_box_threshold,
                self.person_text_threshold,
            )

        split = width // 2
        overlap = max(24, width // 12)
        tiles = [
            (0, top, lower[:, :min(width, split + overlap), :]),
            (max(0, split - overlap), top, lower[:, max(0, split - overlap):, :]),
        ]
        detections: list[Detection] = []
        for offset_x, offset_y, tile in tiles:
            detections.extend(
                self._infer(
                    tile,
                    PERSON_PROMPTS,
                    self.person_box_threshold,
                    self.person_text_threshold,
                    offset=(offset_x, offset_y),
                )
            )

        if self.scan_profile == "deep":
            detections.extend(
                self._infer(
                    rgb,
                    PERSON_PROMPTS,
                    self.person_box_threshold,
                    self.person_text_threshold,
                )
            )
        return detections

    def _deduplicate(self, candidates: list[Detection]) -> list[Detection]:
        """Suppress duplicate prompt synonyms, but preserve adjacent people."""
        grouped: dict[str, list[Detection]] = defaultdict(list)
        for detection in candidates:
            grouped[detection.family].append(detection)

        kept: list[Detection] = []
        for family, group in grouped.items():
            group.sort(key=lambda item: item.confidence or 0.0, reverse=True)
            selected: list[Detection] = []
            overlap_limit = 0.84 if family == "PERSON" else 0.58
            for candidate in group:
                if any(_box_iou(candidate.bbox, other.bbox) >= overlap_limit
                       for other in selected):
                    continue
                selected.append(candidate)
            kept.extend(selected)

        kept.sort(key=lambda item: item.confidence or 0.0, reverse=True)
        return kept[:self.max_detections]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        detect_started = time.perf_counter()
        self.last_passes = 0
        candidates: list[Detection] = []
        if self.detect_people:
            candidates.extend(self._person_pass(frame))

        # Each selected caption remains below Grounding DINO's text-token budget.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for batch in self.prompt_batches:
            candidates.extend(
                self._infer(
                    rgb,
                    batch,
                    self.box_threshold,
                    self.text_threshold,
                )
            )

        result = self._deduplicate(candidates)
        self.last_detect_seconds = time.perf_counter() - detect_started
        return result
