from __future__ import annotations

import math
from typing import Any


def _iou(first: list[float], second: list[float]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


class ParticipantTracker:
    """Short-gap spatial tracking only; no appearance embeddings or identity."""

    def __init__(
        self,
        maximum_gap_seconds: float = 2.0,
        maximum_center_distance_ratio: float = 0.2,
    ) -> None:
        self.maximum_gap_seconds = float(maximum_gap_seconds)
        self.maximum_center_distance_ratio = float(maximum_center_distance_ratio)
        self._tracks: dict[str, dict[str, Any]] = {}
        self._next_track_number = 1

    @staticmethod
    def _center(bbox: list[float]) -> tuple[float, float]:
        x, y, width, height = bbox
        return x + width / 2, y + height / 2

    def update(
        self,
        timestamp: float,
        detections: list[dict[str, Any]],
        frame_size: tuple[int, int],
    ) -> list[dict[str, Any]]:
        width, height = frame_size
        diagonal = math.hypot(width, height)
        maximum_distance = diagonal * self.maximum_center_distance_ratio

        available = {
            track_id
            for track_id, track in self._tracks.items()
            if timestamp - track["last_timestamp"] <= self.maximum_gap_seconds
        }
        assignments: dict[int, str] = {}
        candidates = []
        for detection_index, detection in enumerate(detections):
            det_box = detection["bbox"]
            det_center = self._center(det_box)
            for track_id in available:
                track = self._tracks[track_id]
                track_center = self._center(track["bbox"])
                distance = math.hypot(
                    det_center[0] - track_center[0],
                    det_center[1] - track_center[1],
                )
                overlap = _iou(det_box, track["bbox"])
                if overlap > 0 or distance <= maximum_distance:
                    cost = distance / max(diagonal, 1.0) + (1.0 - overlap)
                    candidates.append((cost, detection_index, track_id))

        used_tracks = set()
        used_detections = set()
        for _, detection_index, track_id in sorted(candidates):
            if detection_index in used_detections or track_id in used_tracks:
                continue
            assignments[detection_index] = track_id
            used_detections.add(detection_index)
            used_tracks.add(track_id)

        observations = []
        for index, detection in enumerate(detections):
            track_id = assignments.get(index)
            if track_id is None:
                track_id = f"FACE_TRACK_{self._next_track_number:03d}"
                self._next_track_number += 1
            self._tracks[track_id] = {
                "bbox": list(detection["bbox"]),
                "last_timestamp": float(timestamp),
            }
            observations.append({
                **detection,
                "track_id": track_id,
                "timestamp": float(timestamp),
            })
        return observations
