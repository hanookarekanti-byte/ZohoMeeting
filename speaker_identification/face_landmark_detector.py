from __future__ import annotations

from typing import Any


LANDMARK_NAMES = (
    "right_eye",
    "left_eye",
    "nose_tip",
    "mouth_right",
    "mouth_left",
)


def extract_face_landmarks(face: dict[str, Any]) -> dict[str, list[float]]:
    """Name YuNet's five localization points; this is not face recognition."""
    points = face.get("landmarks") or []
    if len(points) != len(LANDMARK_NAMES):
        return {}
    return {
        name: [float(point[0]), float(point[1])]
        for name, point in zip(LANDMARK_NAMES, points)
    }


def mouth_region(
    face: dict[str, Any],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int] | None:
    points = extract_face_landmarks(face)
    if not points:
        return None

    right = points["mouth_right"]
    left = points["mouth_left"]
    center_x = (right[0] + left[0]) / 2
    center_y = (right[1] + left[1]) / 2
    mouth_width = max(1.0, abs(right[0] - left[0]))
    face_height = max(1.0, float(face.get("bbox", [0, 0, 0, 1])[3]))

    region_width = max(mouth_width * 1.8, face_height * 0.32)
    region_height = max(mouth_width * 0.8, face_height * 0.18)
    x1 = max(0, int(center_x - region_width / 2))
    y1 = max(0, int(center_y - region_height / 2))
    x2 = min(frame_width, int(center_x + region_width / 2))
    y2 = min(frame_height, int(center_y + region_height / 2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2
