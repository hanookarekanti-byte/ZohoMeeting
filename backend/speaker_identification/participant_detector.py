from __future__ import annotations

from pathlib import Path
from typing import Any


class ParticipantDetector:
    """Detect face locations with YuNet; never computes identity features."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 320,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
    ) -> None:
        import cv2

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"YuNet face detector model is missing: {model_path}. "
                "Set ZOHOMEETINGIQ_YUNET_MODEL to a locally verified model file."
            )
        self._cv2 = cv2
        self._input_size = int(input_size)
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (self._input_size, self._input_size),
            float(score_threshold),
            float(nms_threshold),
            5000,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )
        self.model_name = "OpenCV Zoo YuNet face_detection_yunet_2023mar.onnx"
        self.device = "cpu"

    def detect(self, frame: Any) -> list[dict[str, Any]]:
        cv2 = self._cv2
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return []

        scale = min(
            self._input_size / float(width),
            self._input_size / float(height),
        )
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        pad_x = (self._input_size - resized_width) // 2
        pad_y = (self._input_size - resized_height) // 2
        canvas = cv2.copyMakeBorder(
            resized,
            pad_y,
            self._input_size - resized_height - pad_y,
            pad_x,
            self._input_size - resized_width - pad_x,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        _, detections = self._detector.detect(canvas)
        if detections is None:
            return []

        inverse_scale = 1.0 / scale
        result = []
        for row in detections:
            x, y, box_width, box_height = row[:4]
            left = max(0.0, (float(x) - pad_x) * inverse_scale)
            top = max(0.0, (float(y) - pad_y) * inverse_scale)
            right = min(float(width), (float(x + box_width) - pad_x) * inverse_scale)
            bottom = min(float(height), (float(y + box_height) - pad_y) * inverse_scale)
            if right <= left or bottom <= top:
                continue
            landmarks = []
            raw_points = row[4:14].reshape(5, 2)
            for point_x, point_y in raw_points:
                landmarks.append([
                    float((point_x - pad_x) * inverse_scale),
                    float((point_y - pad_y) * inverse_scale),
                ])
            result.append({
                "bbox": [left, top, right - left, bottom - top],
                "landmarks": landmarks,
                "score": float(row[14]),
            })
        return result
