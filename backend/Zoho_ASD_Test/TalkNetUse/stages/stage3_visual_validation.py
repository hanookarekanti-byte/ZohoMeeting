
import cv2
import json

from config import OUTPUT_DIR as VIDEO_OUTPUT_DIR, VIDEO_PATH

DETECTIONS_PATH = VIDEO_OUTPUT_DIR / "working" / "face_detections.json"

OUTPUT_DIR = VIDEO_OUTPUT_DIR / "validation"

# Generate a 60-second preview initially.
PREVIEW_DURATION_SECONDS = 60


def load_detections(path):
    """Load face detections from Stage 3 JSON."""

    if not path.exists():
        raise FileNotFoundError(
            f"Face detections file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Support either of the common top-level list names.
    detections = data.get("detections", data.get("frames"))

    if not isinstance(detections, list):
        raise ValueError(
            "JSON must contain a 'detections' or 'frames' list."
        )

    detection_map = {}

    for item in detections:
        frame_index = int(item["frame_index"])
        faces = item.get("faces", [])

        detection_map[frame_index] = faces

    return detection_map


def draw_faces(frame, faces):
    """Draw detected face boxes and confidence values."""

    height, width = frame.shape[:2]

    for face_number, face in enumerate(faces, start=1):

        bbox = face["bbox"]

        x1, y1, x2, y2 = map(int, bbox)

        # Keep coordinates within the image.
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        confidence = float(face.get("confidence", 0.0))

        # Green face bounding box.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"Face {face_number} | {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    return frame


def generate_preview():

    print("=" * 60)
    print("STAGE 3: VISUAL VALIDATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Original video not found: {VIDEO_PATH}"
        )

    print("\nLoading face detections...")
    detection_map = load_detections(DETECTIONS_PATH)

    print(f"Detection frames loaded: {len(detection_map)}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS.")

    total_frames = int(PREVIEW_DURATION_SECONDS * fps)

    output_path = OUTPUT_DIR / "annotated_preview_60s.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    print("\nGenerating annotated preview...")
    print(f"Video FPS: {fps}")
    print(f"Resolution: {width}x{height}")
    print(f"Preview duration: {PREVIEW_DURATION_SECONDS} seconds")

    frame_index = 0
    last_faces = []

    while frame_index < total_frames:

        ret, frame = cap.read()

        if not ret:
            break

        # Update detections every time we reach a sampled frame.
        # Between samples, hold the previous boxes for visual review.
        if frame_index in detection_map:
            last_faces = detection_map[frame_index]

        frame = draw_faces(frame, last_faces)

        timestamp = frame_index / fps

        cv2.putText(
            frame,
            f"Time: {timestamp:.2f}s | Frame: {frame_index}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Detected faces: {len(last_faces)}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        writer.write(frame)

        frame_index += 1

        if frame_index % int(fps * 10) == 0:
            print(
                f"Processed {frame_index / fps:.0f} "
                f"of {PREVIEW_DURATION_SECONDS} seconds"
            )

    cap.release()
    writer.release()

    print("\n" + "=" * 60)
    print("VISUAL VALIDATION PREVIEW COMPLETED")
    print("=" * 60)

    print(f"Frames written: {frame_index}")
    print(f"Output video: {output_path}")

    if frame_index == 0:
        raise RuntimeError("No video frames were written.")

    print("\nOpen the output MP4 and inspect the bounding boxes.")


if __name__ == "__main__":
    generate_preview()
