
import json
import math
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from config import OUTPUT_DIR as VIDEO_OUTPUT_DIR, REPORT_DIR

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

DETECTIONS_PATH = (
    VIDEO_OUTPUT_DIR / "working" / "face_detections.json"
)

OUTPUT_DIR = VIDEO_OUTPUT_DIR / "working"
PREVIEW_DIR = VIDEO_OUTPUT_DIR / "validation"

MAX_AGE_SAMPLES = 10       # 10 samples at 5 FPS = 2 seconds
MAX_NORMALIZED_DISTANCE = 1.5
IOU_WEIGHT = 0.65
DISTANCE_WEIGHT = 0.35

PREVIEW_DURATION_SECONDS = 60


# --------------------------------------------------
# GEOMETRY FUNCTIONS
# --------------------------------------------------

def calculate_iou(box_a, box_b):
    """Calculate intersection over union for two boxes."""

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection_width = max(0, ix2 - ix1)
    intersection_height = max(0, iy2 - iy1)

    intersection = intersection_width * intersection_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_center(box):
    x1, y1, x2, y2 = box

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0
    )


def calculate_normalized_distance(box_a, box_b):
    """Measure center movement relative to face size."""

    center_a = calculate_center(box_a)
    center_b = calculate_center(box_b)

    distance = math.dist(center_a, center_b)

    width_a = max(1.0, box_a[2] - box_a[0])
    height_a = max(1.0, box_a[3] - box_a[1])

    width_b = max(1.0, box_b[2] - box_b[0])
    height_b = max(1.0, box_b[3] - box_b[1])

    diagonal_a = math.hypot(width_a, height_a)
    diagonal_b = math.hypot(width_b, height_b)

    reference_size = max(
        1.0,
        (diagonal_a + diagonal_b) / 2.0
    )

    return distance / reference_size


# --------------------------------------------------
# LOAD STAGE 3 DETECTIONS
# --------------------------------------------------

def load_detections():

    if not DETECTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Detection JSON not found: {DETECTIONS_PATH}"
        )

    with open(DETECTIONS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    detections = data.get("detections")

    if not isinstance(detections, list):
        raise ValueError(
            "Expected a top-level 'detections' list in face_detections.json"
        )

    detections.sort(
        key=lambda item: int(item["frame_index"])
    )

    if not detections:
        raise ValueError("No detection frames found.")

    return detections


# --------------------------------------------------
# TRACK MATCHING
# --------------------------------------------------

def calculate_match_cost(track_box, detection_box):

    iou = calculate_iou(track_box, detection_box)

    normalized_distance = calculate_normalized_distance(
        track_box,
        detection_box
    )

    # Reject detections that are too far away and do not overlap.
    if (
        iou < 0.01
        and normalized_distance > MAX_NORMALIZED_DISTANCE
    ):
        return None

    normalized_distance = min(
        normalized_distance / MAX_NORMALIZED_DISTANCE,
        1.0
    )

    cost = (
        IOU_WEIGHT * (1.0 - iou)
        + DISTANCE_WEIGHT * normalized_distance
    )

    return cost


# --------------------------------------------------
# FACE TRACKING
# --------------------------------------------------

def track_faces(detection_frames):

    tracks = {}
    tracked_frames = []

    next_track_number = 1

    for sample_number, frame_data in enumerate(detection_frames):

        frame_index = int(frame_data["frame_index"])
        timestamp = float(frame_data["timestamp_seconds"])

        raw_faces = frame_data.get("faces", [])
        current_faces = []

        for face in raw_faces:
            bbox = face.get("bbox")

            if not bbox or len(bbox) != 4:
                continue

            bbox = [float(value) for value in bbox]

            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue

            current_faces.append({
                "bbox": bbox,
                "confidence": float(face.get("confidence", 0.0))
            })

        assigned_ids = [None] * len(current_faces)

        active_track_ids = [
            track_id
            for track_id, track in tracks.items()
            if sample_number - track["last_seen_sample"]
            <= MAX_AGE_SAMPLES
        ]

        if active_track_ids and current_faces:

            cost_matrix = np.full(
                (len(active_track_ids), len(current_faces)),
                1000.0,
                dtype=np.float64
            )

            for track_position, track_id in enumerate(active_track_ids):

                previous_box = tracks[track_id]["bbox"]

                for detection_position, face in enumerate(current_faces):

                    cost = calculate_match_cost(
                        previous_box,
                        face["bbox"]
                    )

                    if cost is not None:
                        cost_matrix[
                            track_position,
                            detection_position
                        ] = cost

            row_indices, column_indices = linear_sum_assignment(
                cost_matrix
            )

            for row, column in zip(row_indices, column_indices):

                cost = cost_matrix[row, column]

                if cost >= 0.85:
                    continue

                track_id = active_track_ids[row]
                face = current_faces[column]

                tracks[track_id]["bbox"] = face["bbox"]
                tracks[track_id]["last_seen_sample"] = sample_number
                tracks[track_id]["last_seen_frame"] = frame_index
                tracks[track_id]["last_seen_timestamp"] = timestamp
                tracks[track_id]["observations"] += 1

                assigned_ids[column] = track_id

        # Create new tracks for detections without a match.
        for detection_position, face in enumerate(current_faces):

            if assigned_ids[detection_position] is not None:
                continue

            track_id = f"FACE_{next_track_number:03d}"
            next_track_number += 1

            tracks[track_id] = {
                "bbox": face["bbox"],
                "first_seen_sample": sample_number,
                "last_seen_sample": sample_number,
                "first_seen_frame": frame_index,
                "last_seen_frame": frame_index,
                "first_seen_timestamp": timestamp,
                "last_seen_timestamp": timestamp,
                "observations": 1
            }

            assigned_ids[detection_position] = track_id

        frame_faces = []

        for detection_position, face in enumerate(current_faces):

            frame_faces.append({
                "track_id": assigned_ids[detection_position],
                "bbox": face["bbox"],
                "confidence": face["confidence"]
            })

        tracked_frames.append({
            "frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "faces": frame_faces
        })

        if (sample_number + 1) % 500 == 0:
            print(
                f"Tracked {sample_number + 1} "
                f"/ {len(detection_frames)} sampled frames"
            )

    return tracks, tracked_frames


# --------------------------------------------------
# TRACKED PREVIEW
# --------------------------------------------------

def track_color(track_id):
    """Generate a repeatable color for each track."""

    number = int(track_id.split("_")[1])

    hue = (number * 37) % 180

    hsv = np.uint8([[[hue, 220, 255]]])

    bgr = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )[0][0]

    return tuple(int(value) for value in bgr)


def create_tracked_preview(tracked_frames):

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        PREVIEW_DIR / "stage4_face_tracking_preview.mp4"
    )

    preview_frames = [
        frame
        for frame in tracked_frames
        if frame["timestamp_seconds"] < PREVIEW_DURATION_SECONDS
    ]

    if not preview_frames:
        print("No frames available for preview.")
        return None

    # Stage 3 sampled at 5 FPS.
    preview_fps = 5.0

    first_frame = preview_frames[0]

    # Read dimensions from the original video.
    from config import VIDEO_PATH

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        preview_fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create tracking preview.")

    for frame_data in preview_frames:

        frame_index = int(frame_data["frame_index"])

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        ret, frame = cap.read()

        if not ret:
            continue

        for face in frame_data["faces"]:

            track_id = face["track_id"]
            x1, y1, x2, y2 = map(int, face["bbox"])

            color = track_color(track_id)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                track_id,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        timestamp = float(frame_data["timestamp_seconds"])

        cv2.putText(
            frame,
            f"Time: {timestamp:.2f}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        writer.write(frame)

    cap.release()
    writer.release()

    return output_path


# --------------------------------------------------
# SAVE OUTPUTS AND REPORT
# --------------------------------------------------

def save_results(tracks, tracked_frames, elapsed_seconds):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    tracked_json_path = OUTPUT_DIR / "tracked_faces.json"

    track_summary = {}

    for track_id, track in tracks.items():

        track_summary[track_id] = {
            "first_seen_frame": track["first_seen_frame"],
            "last_seen_frame": track["last_seen_frame"],
            "first_seen_timestamp": track["first_seen_timestamp"],
            "last_seen_timestamp": track["last_seen_timestamp"],
            "observations": track["observations"]
        }

    output_data = {
        "stage": "Stage 4 - Face Tracking",
        "tracking_method": "IoU + normalized center distance + Hungarian assignment",
        "max_age_samples": MAX_AGE_SAMPLES,
        "tracked_frames": tracked_frames,
        "tracks": track_summary
    }

    with open(tracked_json_path, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)

    report = {
        "stage": "Stage 4 - Face Tracking",
        "status": "PASSED",
        "input_file": str(DETECTIONS_PATH),
        "tracked_faces_file": str(tracked_json_path),
        "sampled_frame_count": len(tracked_frames),
        "unique_track_count": len(tracks),
        "total_track_observations": sum(
            track["observations"]
            for track in tracks.values()
        ),
        "max_age_samples": MAX_AGE_SAMPLES,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "tracks": track_summary
    }

    report_path = REPORT_DIR / "stage4_tracking_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return tracked_json_path, report_path


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("STAGE 4: FACE TRACKING")
    print("=" * 60)

    start_time = time.time()

    print("\nLoading Stage 3 detections...")
    detection_frames = load_detections()

    print(f"Detection frames: {len(detection_frames)}")

    print("\nStarting face tracking...")
    tracks, tracked_frames = track_faces(detection_frames)

    elapsed_seconds = time.time() - start_time

    tracked_json_path, report_path = save_results(
        tracks,
        tracked_frames,
        elapsed_seconds
    )

    print("\nGenerating tracking preview...")
    preview_path = create_tracked_preview(tracked_frames)

    print("\n" + "=" * 60)
    print("STAGE 4 COMPLETED")
    print("=" * 60)

    print(f"Unique face tracks: {len(tracks)}")
    print(f"Total observations: {sum(t['observations'] for t in tracks.values())}")
    print(f"Elapsed time: {elapsed_seconds:.2f} seconds")

    print(f"\nTracked faces JSON: {tracked_json_path}")
    print(f"Tracking report: {report_path}")

    if preview_path:
        print(f"Tracking preview: {preview_path}")


if __name__ == "__main__":
    main()
