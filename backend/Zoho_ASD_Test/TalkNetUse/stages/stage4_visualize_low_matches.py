import json

import cv2
import numpy as np

from config import OUTPUT_DIR as VIDEO_OUTPUT_DIR, VIDEO_PATH

DETECTIONS_PATH = (
    VIDEO_OUTPUT_DIR / "working" / "face_detections.json"
)

REPORT_PATH = (
    VIDEO_OUTPUT_DIR
    / "working"
    / "face_embedding_test"
    / "embedding_comparison_report.json"
)

OUTPUT_DIR = (
    VIDEO_OUTPUT_DIR
    / "validation"
    / "embedding_match_candidates_low"
)

PADDING_RATIO = 0.20
IMAGE_SIZE = 260
LOW_MATCHES = 15


def extract_crop(frame, bbox):
    height, width = frame.shape[:2]

    x1, y1, x2, y2 = bbox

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
        return None

    scale = min(
        IMAGE_SIZE / crop.shape[1],
        IMAGE_SIZE / crop.shape[0]
    )

    new_width = max(1, int(crop.shape[1] * scale))
    new_height = max(1, int(crop.shape[0] * scale))

    resized = cv2.resize(
        crop,
        (new_width, new_height),
        interpolation=cv2.INTER_CUBIC
    )

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DETECTIONS_PATH, "r", encoding="utf-8") as f:
        detection_data = json.load(f)

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)

    detection_lookup = {
        item["frame_index"]: item
        for item in detection_data["detections"]
    }

    timestamp_to_frame = {
        item["timestamp_seconds"]: item["frame_index"]
        for item in detection_data["detections"]
    }

    embedding_lookup = {
        (item["frame_index"], item["face_number"]): item
        for item in report["face_embeddings"]
    }

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    comparisons = sorted(
        report["cross_timestamp_comparisons"],
        key=lambda x: x["cosine_similarity"]
    )[:LOW_MATCHES]

    print("Generating lowest-similarity candidate images...")
    print("Number of pairs:", len(comparisons))

    for rank, match in enumerate(comparisons, start=1):

        first_frame_index = timestamp_to_frame.get(
            match["first_timestamp"]
        )

        second_frame_index = timestamp_to_frame.get(
            match["second_timestamp"]
        )

        first_record = embedding_lookup.get(
            (first_frame_index, match["first_face_number"])
        )

        second_record = embedding_lookup.get(
            (second_frame_index, match["second_face_number"])
        )

        if first_record is None or second_record is None:
            print(f"Skipping candidate {rank}: embedding record missing")
            continue

        crops = []

        for record in [first_record, second_record]:

            frame_index = record["frame_index"]
            detection = detection_lookup.get(frame_index)

            if detection is None:
                crops.append(None)
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = cap.read()

            if not success:
                crops.append(None)
                continue

            face_index = record["face_number"] - 1

            if face_index >= len(detection["faces"]):
                crops.append(None)
                continue

            face = detection["faces"][face_index]

            crops.append(
                extract_crop(frame, face["bbox"])
            )

        if any(crop is None for crop in crops):
            print(f"Skipping candidate {rank}: crop extraction failed")
            continue

        left, right = crops

        header_height = 65

        canvas = np.zeros(
            (IMAGE_SIZE + header_height, IMAGE_SIZE * 2, 3),
            dtype=np.uint8
        )

        canvas[header_height:, :IMAGE_SIZE] = left
        canvas[header_height:, IMAGE_SIZE:] = right

        cv2.putText(
            canvas,
            (
                f"Low Candidate {rank} | "
                f"Similarity: {match['cosine_similarity']:.5f}"
            ),
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        left_label = (
            f"{match['first_timestamp']:.1f}s "
            f"Face {match['first_face_number']}"
        )

        right_label = (
            f"{match['second_timestamp']:.1f}s "
            f"Face {match['second_face_number']}"
        )

        cv2.putText(
            canvas,
            left_label,
            (8, 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            right_label,
            (IMAGE_SIZE + 8, 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

        output_path = OUTPUT_DIR / f"low_candidate_{rank:02d}.jpg"

        cv2.imwrite(str(output_path), canvas)

        print(f"Saved: {output_path}")

    cap.release()

    print("\nLOW-SIMILARITY VISUALIZATION COMPLETED")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
