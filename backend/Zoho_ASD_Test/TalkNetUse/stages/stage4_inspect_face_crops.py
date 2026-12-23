
import json

import cv2
import numpy as np

from config import OUTPUT_DIR as VIDEO_OUTPUT_DIR, VIDEO_PATH

DETECTIONS_PATH = (
    VIDEO_OUTPUT_DIR / "working" / "face_detections.json"
)

OUTPUT_DIR = VIDEO_OUTPUT_DIR / "validation" / "face_crop_samples"

TIMES_TO_INSPECT = [20, 100, 145, 180]

CROP_SIZE = 180
PADDING_RATIO = 0.20
COLUMNS = 4


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DETECTIONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    detections = data["detections"]

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    print("Generating face crop samples...")

    for target_time in TIMES_TO_INSPECT:

        detection = min(
            detections,
            key=lambda item: abs(
                item["timestamp_seconds"] - target_time
            )
        )

        frame_index = detection["frame_index"]
        actual_time = detection["timestamp_seconds"]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            print(f"Could not read frame at {actual_time}s")
            continue

        height, width = frame.shape[:2]
        faces = detection.get("faces", [])

        if not faces:
            print(f"No faces at {actual_time}s")
            continue

        tiles = []

        for face_number, face in enumerate(faces, start=1):

            x1, y1, x2, y2 = face["bbox"]

            face_width = x2 - x1
            face_height = y2 - y1

            pad_x = face_width * PADDING_RATIO
            pad_y = face_height * PADDING_RATIO

            x1 = max(0, int(x1 - pad_x))
            y1 = max(0, int(y1 - pad_y))
            x2 = min(width, int(x2 + pad_x))
            y2 = min(height, int(y2 + pad_y))

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            resized = cv2.resize(
                crop,
                (CROP_SIZE, CROP_SIZE),
                interpolation=cv2.INTER_CUBIC
            )

            label = (
                f"Face {face_number} | "
                f"{face_width:.0f}x{face_height:.0f}px"
            )

            cv2.putText(
                resized,
                label,
                (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

            tiles.append(resized)

        rows = (len(tiles) + COLUMNS - 1) // COLUMNS

        sheet = np.zeros(
            (rows * CROP_SIZE, COLUMNS * CROP_SIZE, 3),
            dtype=np.uint8
        )

        for index, tile in enumerate(tiles):
            row = index // COLUMNS
            col = index % COLUMNS

            y = row * CROP_SIZE
            x = col * CROP_SIZE

            sheet[y:y + CROP_SIZE, x:x + CROP_SIZE] = tile

        output_path = OUTPUT_DIR / f"crops_{int(actual_time):03d}s.jpg"

        cv2.imwrite(str(output_path), sheet)

        print(
            f"{actual_time:.1f}s | "
            f"{len(tiles)} face crops | "
            f"{output_path}"
        )

    cap.release()

    print("\nFace crop inspection completed.")


if __name__ == "__main__":
    main()
