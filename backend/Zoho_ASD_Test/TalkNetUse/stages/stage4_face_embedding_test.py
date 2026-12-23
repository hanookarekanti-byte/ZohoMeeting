
import json

import cv2
import numpy as np

from config import OUTPUT_DIR as VIDEO_OUTPUT_DIR, PROJECT_DIR, VIDEO_PATH

DETECTIONS_PATH = (
    VIDEO_OUTPUT_DIR / "working" / "face_detections.json"
)

MODEL_DIR = PROJECT_DIR.parent / "model" / "face_embedding"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

OUTPUT_DIR = VIDEO_OUTPUT_DIR / "working" / "face_embedding_test"
REPORT_PATH = OUTPUT_DIR / "embedding_comparison_report.json"

# Compare these gallery-layout timestamps.
TIMES_TO_TEST = [20, 100, 145]

# Minimum size of original S3FD crop.
MIN_FACE_WIDTH = 30
MIN_FACE_HEIGHT = 30

# Keep the same face-crop padding used in our earlier inspection.
PADDING_RATIO = 0.20

# Similarity is cosine similarity, not a probability.
def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).flatten()
    b = np.asarray(b, dtype=np.float32).flatten()

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def load_models():
    detector = cv2.FaceDetectorYN_create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.7,
        0.3,
        5000
    )

    recognizer = cv2.FaceRecognizerSF_create(
        str(SFACE_PATH),
        ""
    )

    return detector, recognizer


def extract_embedding(crop, detector, recognizer):
    height, width = crop.shape[:2]

    if width < MIN_FACE_WIDTH or height < MIN_FACE_HEIGHT:
        return None, "Crop too small"

    detector.setInputSize((width, height))

    _, faces = detector.detect(crop)

    if faces is None or len(faces) == 0:
        return None, "YuNet could not find a face"

    # Use the largest face detected within the S3FD crop.
    face = max(
        faces,
        key=lambda item: max(0, item[2]) * max(0, item[3])
    )

    # Reject multiple-face crops rather than risk embedding the wrong person.
    if len(faces) > 1:
        return None, "Multiple faces detected in crop"

    aligned = recognizer.alignCrop(crop, face)

    feature = recognizer.feature(aligned)

    feature = np.asarray(feature, dtype=np.float32).flatten()

    return feature, "OK"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in [VIDEO_PATH, DETECTIONS_PATH, YUNET_PATH, SFACE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    with open(DETECTIONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    detections = data["detections"]

    detector, recognizer = load_models()

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    records = []

    print("\nFACE EMBEDDING TEST")
    print("=" * 65)

    for target_time in TIMES_TO_TEST:

        detection = min(
            detections,
            key=lambda item: abs(
                item["timestamp_seconds"] - target_time
            )
        )

        timestamp = detection["timestamp_seconds"]
        frame_index = detection["frame_index"]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        success, frame = cap.read()

        if not success:
            print(f"Could not read frame at {timestamp}s")
            continue

        frame_height, frame_width = frame.shape[:2]

        print(f"\nTimestamp: {timestamp:.1f}s")

        for face_number, face in enumerate(
            detection.get("faces", []), start=1
        ):

            x1, y1, x2, y2 = face["bbox"]

            face_width = x2 - x1
            face_height = y2 - y1

            pad_x = face_width * PADDING_RATIO
            pad_y = face_height * PADDING_RATIO

            x1 = max(0, int(x1 - pad_x))
            y1 = max(0, int(y1 - pad_y))
            x2 = min(frame_width, int(x2 + pad_x))
            y2 = min(frame_height, int(y2 + pad_y))

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            embedding, status = extract_embedding(
                crop, detector, recognizer
            )

            record = {
                "timestamp_seconds": timestamp,
                "frame_index": frame_index,
                "face_number": face_number,
                "bbox_original_size": [
                    round(float(face_width), 2),
                    round(float(face_height), 2)
                ],
                "detection_confidence": float(face["confidence"]),
                "embedding_status": status,
                "embedding": (
                    embedding.tolist()
                    if embedding is not None
                    else None
                )
            }

            records.append(record)

            print(
                f"Face {face_number:02d} | "
                f"{face_width:.0f}x{face_height:.0f}px | "
                f"{status}"
            )

    cap.release()

    valid_records = [
        item for item in records
        if item["embedding"] is not None
    ]

    comparisons = []

    for i in range(len(valid_records)):
        for j in range(i + 1, len(valid_records)):

            first = valid_records[i]
            second = valid_records[j]

            # Only compare observations from different timestamps.
            if (
                first["timestamp_seconds"]
                == second["timestamp_seconds"]
            ):
                continue

            similarity = cosine_similarity(
                first["embedding"],
                second["embedding"]
            )

            comparisons.append({
                "first_timestamp": first["timestamp_seconds"],
                "first_face_number": first["face_number"],
                "second_timestamp": second["timestamp_seconds"],
                "second_face_number": second["face_number"],
                "cosine_similarity": round(similarity, 5)
            })

    report = {
        "stage": "stage4_face_embedding_test",
        "model": "OpenCV SFace",
        "alignment_model": "OpenCV YuNet",
        "similarity_metric": "cosine_similarity",
        "timestamps_tested": TIMES_TO_TEST,
        "total_face_crops": len(records),
        "successful_embeddings": len(valid_records),
        "failed_embeddings": len(records) - len(valid_records),
        "face_embeddings": records,
        "cross_timestamp_comparisons": sorted(
            comparisons,
            key=lambda item: item["cosine_similarity"],
            reverse=True
        )
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 65)
    print("EMBEDDING TEST COMPLETED")
    print("Total crops:", len(records))
    print("Successful embeddings:", len(valid_records))
    print("Failed embeddings:", len(records) - len(valid_records))
    print("Cross-timestamp comparisons:", len(comparisons))
    print("Report:", REPORT_PATH)

    print("\nTOP 15 CROSS-TIMESTAMP MATCH CANDIDATES")

    for item in report["cross_timestamp_comparisons"][:15]:
        print(
            f"{item['first_timestamp']:6.1f}s Face "
            f"{item['first_face_number']:02d} -> "
            f"{item['second_timestamp']:6.1f}s Face "
            f"{item['second_face_number']:02d} | "
            f"Similarity: {item['cosine_similarity']:.5f}"
        )


if __name__ == "__main__":
    main()
