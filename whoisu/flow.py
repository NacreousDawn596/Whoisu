"""Optical-flow propagation for detections between expensive model scans."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .detection import Detection


class OpticalFlowPropagator:
    """Move existing detection boxes with sparse pyramidal Lucas–Kanade flow.

    This does not classify new objects. It cheaply follows already-detected
    regions on skipped video frames; the semantic detector periodically refreshes
    the boxes and catches newly-entering objects.
    """

    def __init__(self, max_lost_frames: int = 5) -> None:
        self.max_lost_frames = max_lost_frames
        self.lost_frames = 0

    @staticmethod
    def _points(box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, width, height = box
        inset_x = max(2, int(width * 0.18))
        inset_y = max(2, int(height * 0.18))
        points = [
            (x + width * 0.50, y + height * 0.50),
            (x + inset_x, y + inset_y),
            (x + width - inset_x, y + inset_y),
            (x + inset_x, y + height - inset_y),
            (x + width - inset_x, y + height - inset_y),
        ]
        return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)

    def propagate(
        self,
        previous_gray: np.ndarray,
        current_gray: np.ndarray,
        detections: list[Detection],
    ) -> list[Detection]:
        """Return shifted copies of detections without mutating the originals."""
        if not detections:
            self.lost_frames = 0
            return []

        if self.lost_frames >= self.max_lost_frames:
            return []

        propagated: list[Detection] = []
        height, width = current_gray.shape[:2]

        for detection in detections:
            points = self._points(detection.bbox)
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                previous_gray,
                current_gray,
                points,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    20,
                    0.03,
                ),
            )

            dx = dy = 0.0
            if next_points is not None and status is not None:
                valid = status.reshape(-1).astype(bool)
                if np.count_nonzero(valid) > 0:
                    displacement = (
                        next_points.reshape(-1, 2)[valid]
                        - points.reshape(-1, 2)[valid]
                    )
                    dx, dy = np.median(displacement, axis=0).tolist()

            x, y, box_width, box_height = detection.bbox
            new_x = int(round(np.clip(x + dx, 0, max(0, width - box_width))))
            new_y = int(round(np.clip(y + dy, 0, max(0, height - box_height))))
            new_box = (new_x, new_y, box_width, box_height)

            shifted_contour = detection.contour.copy()
            shifted_contour[:, 0, 0] += new_x - x
            shifted_contour[:, 0, 1] += new_y - y

            propagated.append(
                replace(
                    detection,
                    contour=shifted_contour,
                    bbox=new_box,
                    center=(new_x + box_width // 2, new_y + box_height // 2),
                )
            )

        self.lost_frames += 1
        return propagated

    def reset(self) -> None:
        self.lost_frames = 0
