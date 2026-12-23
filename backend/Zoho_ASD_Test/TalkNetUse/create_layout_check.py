import cv2
import json
from pathlib import Path

from config import VIDEO_PATH, OUTPUT_DIR

detections_path = OUTPUT_DIR / "working" / "face_detections.json"
output_dir = OUTPUT_DIR / "validation" / "layout_check"
output_dir.mkdir(parents=True, exist_ok=True)

with open(detections_path, "r", encoding="utf-8") as f:
    data = json.load(f)

detection_map = {
    round(item["timestamp_seconds"], 2): item["faces"]
    for item in data["detections"]
}

cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)

for timestamp in [150, 182, 190]:

    cap.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * fps))
    success, frame = cap.read()

    if not success:
        print(f"Could not read {timestamp}s")
        continue

    # Find the closest Stage 3 detection timestamp.
    nearest_time = min(
        detection_map,
        key=lambda t: abs(t - timestamp)
    )

    faces = detection_map[nearest_time]

    for face in faces:
        x1, y1, x2, y2 = map(int, face["bbox"])

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Face {face['confidence']:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    output_path = output_dir / f"layout_{timestamp}s.jpg"
    cv2.imwrite(str(output_path), frame)

    print(
        f"{timestamp}s: {len(faces)} detected faces -> {output_path}"
    )

cap.release()
print("\nLayout inspection images created.")
