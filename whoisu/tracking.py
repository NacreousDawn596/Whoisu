"""Small centroid tracker to keep labels stable between video frames."""

from __future__ import annotations

import math

from .detection import Detection


class CentroidTracker:
    def __init__(self, max_distance: float = 90.0) -> None:
        self.max_distance = max_distance
        self.next_id = 1
        self.previous: list[tuple[int, tuple[int, int], str]] = []

    def update(self, detections: list[Detection]) -> None:
        available = set(range(len(self.previous)))
        candidates: list[tuple[float, int, int]] = []

        for current_index, detection in enumerate(detections):
            for previous_index, (object_id, center, family) in enumerate(self.previous):
                distance = math.dist(detection.center, center)
                # A family mismatch is allowed: perspective and partial views
                # can change a contour's rough geometric label between frames.
                candidates.append((distance, current_index, previous_index))

        assigned_current: set[int] = set()
        assigned_previous: set[int] = set()
        for distance, current_index, previous_index in sorted(candidates):
            if distance > self.max_distance:
                break
            if current_index in assigned_current or previous_index in assigned_previous:
                continue
            detections[current_index].object_id = self.previous[previous_index][0]
            assigned_current.add(current_index)
            assigned_previous.add(previous_index)

        for index, detection in enumerate(detections):
            if index not in assigned_current:
                detection.object_id = self.next_id
                self.next_id += 1

        self.previous = [
            (int(item.object_id), item.center, item.family)
            for item in detections
            if item.object_id is not None
        ]
