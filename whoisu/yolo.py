"""YOLOv8 ONNX inference using OpenCV DNN (no PyTorch at runtime)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detection import Detection


COCO_CLASSES = (
    "PERSON", "BICYCLE", "CAR", "MOTORCYCLE", "AIRPLANE", "BUS", "TRAIN",
    "TRUCK", "BOAT", "TRAFFIC LIGHT", "FIRE HYDRANT", "STOP SIGN",
    "PARKING METER", "BENCH", "BIRD", "CAT", "DOG", "HORSE", "SHEEP",
    "COW", "ELEPHANT", "BEAR", "ZEBRA", "GIRAFFE", "BACKPACK", "UMBRELLA",
    "HANDBAG", "TIE", "SUITCASE", "FRISBEE", "SKIS", "SNOWBOARD",
    "SPORTS BALL", "KITE", "BASEBALL BAT", "BASEBALL GLOVE", "SKATEBOARD",
    "SURFBOARD", "TENNIS RACKET", "BOTTLE", "WINE GLASS", "CUP", "FORK",
    "KNIFE", "SPOON", "BOWL", "BANANA", "APPLE", "SANDWICH", "ORANGE",
    "BROCCOLI", "CARROT", "HOT DOG", "PIZZA", "DONUT", "CAKE", "CHAIR",
    "COUCH", "POTTED PLANT", "BED", "DINING TABLE", "TOILET", "TV",
    "LAPTOP", "MOUSE", "REMOTE", "KEYBOARD", "CELL PHONE", "MICROWAVE",
    "OVEN", "TOASTER", "SINK", "REFRIGERATOR", "BOOK", "CLOCK", "VASE",
    "SCISSORS", "TEDDY BEAR", "HAIR DRIER", "TOOTHBRUSH",
)


class YOLOONNXDetector:
    """YOLOv8n COCO detector. Export a 640px ONNX model before using it."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 640,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        max_detections: int = 80,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {model_path}")
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.max_detections = max_detections

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height))
        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (self.input_size, self.input_size),
            swapRB=True, crop=False,
        )
        self.net.setInput(blob)
        raw = np.asarray(self.net.forward())
        predictions = raw.squeeze()
        if predictions.ndim != 2:
            raise RuntimeError(
                f"Unexpected YOLO output shape {raw.shape}; expected a YOLOv8 "
                "detection model exported for 640x640 input."
            )

        # Ultralytics YOLOv8 COCO export: [1, 84, 8400] or [1, 8400, 84].
        if predictions.shape[0] == 4 + len(COCO_CLASSES):
            predictions = predictions.T
        if predictions.shape[1] != 4 + len(COCO_CLASSES):
            raise RuntimeError(
                f"Unexpected YOLO output shape {predictions.shape}; expected "
                "4 box values + 80 COCO class scores (YOLOv8 detect model)."
            )

        by_class: dict[int, list[tuple[list[int], float]]] = {}
        for row in predictions:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if confidence < self.confidence_threshold:
                continue

            center_x, center_y, box_width, box_height = map(float, row[:4])
            x1 = int(round((center_x - box_width / 2 - pad_x) / scale))
            y1 = int(round((center_y - box_height / 2 - pad_y) / scale))
            x2 = int(round((center_x + box_width / 2 - pad_x) / scale))
            y2 = int(round((center_y + box_height / 2 - pad_y) / scale))
            x1, y1 = max(0, min(width - 1, x1)), max(0, min(height - 1, y1))
            x2, y2 = max(0, min(width, x2)), max(0, min(height, y2))
            box_width, box_height = x2 - x1, y2 - y1
            if box_width < 4 or box_height < 4:
                continue
            by_class.setdefault(class_id, []).append(
                ([x1, y1, box_width, box_height], confidence)
            )

        detections: list[Detection] = []
        for class_id, candidates in by_class.items():
            boxes = [item[0] for item in candidates]
            scores = [item[1] for item in candidates]
            selected = cv2.dnn.NMSBoxes(
                boxes, scores, self.confidence_threshold, self.nms_threshold
            )
            for index in np.asarray(selected).reshape(-1) if len(selected) else []:
                box, confidence = candidates[int(index)]
                x, y, box_width, box_height = box
                contour = np.array(
                    [[[x, y]], [[x + box_width, y]],
                     [[x + box_width, y + box_height]], [[x, y + box_height]]],
                    dtype=np.int32,
                )
                detections.append(
                    Detection(
                        contour=contour,
                        bbox=(x, y, box_width, box_height),
                        center=(x + box_width // 2, y + box_height // 2),
                        area=float(box_width * box_height),
                        family=COCO_CLASSES[class_id],
                        confidence=confidence,
                    )
                )

        detections.sort(key=lambda item: item.confidence or 0.0, reverse=True)
        return detections[:self.max_detections]
