from __future__ import annotations

from typing import Any

from .face_landmark_detector import mouth_region


def mouth_motion_score(
    previous_frame: Any,
    current_frame: Any,
    previous_face: dict[str, Any],
    current_face: dict[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Measure normalized lower-face optical flow as a candidate-only signal."""
    import cv2
    import numpy as np

    if elapsed_seconds <= 0:
        return {"available": False, "reason": "Non-positive frame interval."}

    previous_height, previous_width = previous_frame.shape[:2]
    current_height, current_width = current_frame.shape[:2]
    previous_region = mouth_region(
        previous_face, previous_width, previous_height
    )
    current_region = mouth_region(current_face, current_width, current_height)
    if previous_region is None or current_region is None:
        return {"available": False, "reason": "Mouth landmarks are unavailable."}

    def normalize_crop(frame: Any, region: tuple[int, int, int, int]) -> Any:
        x1, y1, x2, y2 = region
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA)

    previous_gray = normalize_crop(previous_frame, previous_region)
    current_gray = normalize_crop(current_frame, current_region)
    if previous_gray is None or current_gray is None:
        return {"available": False, "reason": "Mouth region is empty."}

    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        0.5,
        2,
        9,
        2,
        5,
        1.1,
        0,
    )
    magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
    raw_motion = float(np.median(magnitude))
    current_face_width = max(1.0, float(current_face["bbox"][2]))
    normalized_motion = raw_motion / current_face_width / elapsed_seconds
    return {
        "available": True,
        "raw_optical_flow": raw_motion,
        "normalized_motion_per_second": float(normalized_motion),
        "device": "cpu",
    }
