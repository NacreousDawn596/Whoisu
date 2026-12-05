"""Centroid tracker with class-aware association for video frames."""
from __future__ import annotations

import math

from .detection import Detection


class CentroidTracker:
    def __init__(self, max_distance: float = 90.0) -> None:
        self.max_distance = max_distance
        self.next_id = 1
        self.previous: list[tuple[int, tuple[int, int], str]] = []

    def update(self, detections: list[Detection]) -> None:
        candidates: list[tuple[float, int, int]] = []
        for current_index, detection in enumerate(detections):
            for previous_index, (object_id, center, family) in enumerate(self.previous):
                # Don't transfer an ID from a car to a person just because their
                # centroids happen to be nearby.
                if detection.family != family:
                    continue
                distance = math.dist(detection.center, center)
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
