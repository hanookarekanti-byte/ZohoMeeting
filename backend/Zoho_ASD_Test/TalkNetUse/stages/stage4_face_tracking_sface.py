
import json
import time
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# Add the talknetuse project directory to Python's import path.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config import VIDEO_PATH, OUTPUT_DIR, REPORT_DIR


# ============================================================
# PATHS
# ============================================================

DETECTIONS_PATH = (
    OUTPUT_DIR / "working" / "face_detections.json"
)

MODEL_DIR = PROJECT_DIR.parent / "model" / "face_embedding"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

SFACE_OUTPUT_DIR = OUTPUT_DIR / "working" / "sface_tracking"

TRACKED_JSON_PATH = (
    SFACE_OUTPUT_DIR / "tracked_faces_sface.json"
)

REPORT_PATH = (
    REPORT_DIR / "stage4_sface_tracking_report.json"
)

PREVIEW_PATH = (
    OUTPUT_DIR / "validation" /
    "stage4_sface_tracking_preview.mp4"
)


# ============================================================
# CONFIGURATION
# ============================================================

MIN_FACE_WIDTH = 30
MIN_FACE_HEIGHT = 30

PADDING_RATIO = 0.20

# Initial values only. These are NOT universally validated.
MIN_SIMILARITY = 0.55
MIN_AMBIGUITY_MARGIN = 0.04

PREVIEW_DURATION_SECONDS = 210
PREVIEW_FPS = 5

# Invalid assignment cost for Hungarian algorithm.
INVALID_COST = 1000.0


# ============================================================
# COSINE SIMILARITY
# ============================================================

def normalize_embedding(embedding):

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    ).flatten()

    norm = np.linalg.norm(embedding)

    if norm == 0:
        return None

    return embedding / norm


def cosine_similarity(embedding_a, embedding_b):

    a = normalize_embedding(embedding_a)
    b = normalize_embedding(embedding_b)

    if a is None or b is None:
        return -1.0

    return float(np.dot(a, b))


# ============================================================
# LOAD YUNET AND SFACE
# ============================================================

def load_models():

    if not YUNET_PATH.exists():
        raise FileNotFoundError(YUNET_PATH)

    if not SFACE_PATH.exists():
        raise FileNotFoundError(SFACE_PATH)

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

    print("YuNet loaded successfully.")
    print("SFace loaded successfully.")

    return detector, recognizer


# ============================================================
# EXTRACT FACE EMBEDDING
# Same extraction approach as the embedding test.
# ============================================================

def extract_embedding(crop, detector, recognizer):

    height, width = crop.shape[:2]

    if width < MIN_FACE_WIDTH or height < MIN_FACE_HEIGHT:
        return None, "Crop too small"

    detector.setInputSize((width, height))

    _, faces = detector.detect(crop)

    if faces is None or len(faces) == 0:
        return None, "YuNet could not find a face"

    if len(faces) > 1:
        return None, "Multiple faces detected in crop"

    face = max(
        faces,
        key=lambda item: max(0, item[2]) * max(0, item[3])
    )

    aligned = recognizer.alignCrop(crop, face)

    feature = recognizer.feature(aligned)

    feature = np.asarray(
        feature,
        dtype=np.float32
    ).flatten()

    embedding = normalize_embedding(feature)

    if embedding is None:
        return None, "Invalid embedding"

    return embedding, "OK"


# ============================================================
# CROP FACE FROM ORIGINAL VIDEO FRAME
# ============================================================

def create_face_crop(frame, bbox):

    frame_height, frame_width = frame.shape[:2]

    x1, y1, x2, y2 = map(float, bbox)

    face_width = x2 - x1
    face_height = y2 - y1

    if face_width <= 0 or face_height <= 0:
        return None

    pad_x = face_width * PADDING_RATIO
    pad_y = face_height * PADDING_RATIO

    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))

    x2 = min(frame_width, int(x2 + pad_x))
    y2 = min(frame_height, int(y2 + pad_y))

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


# ============================================================
# LOAD S3FD DETECTIONS
# ============================================================

def load_detections():

    if not DETECTIONS_PATH.exists():
        raise FileNotFoundError(DETECTIONS_PATH)

    with open(
        DETECTIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    detections = data["detections"]

    detections.sort(
        key=lambda item: item["frame_index"]
    )

    return detections


# ============================================================
# CREATE A NEW FACE TRACK
# ============================================================

def create_track(
    tracks,
    embedding,
    frame_index,
    timestamp,
    bbox,
    confidence,
    embedding_status
):

    track_id = f"FACE_{len(tracks) + 1:03d}"

    tracks[track_id] = {

        "first_seen_frame": frame_index,
        "last_seen_frame": frame_index,

        "first_seen_timestamp": timestamp,
        "last_seen_timestamp": timestamp,

        "observations": 1,

        "embedding_count": 0,

        "prototype": None,

        "embedding_status": embedding_status
    }

    if embedding is not None:

        tracks[track_id]["prototype"] = embedding.copy()

        tracks[track_id]["embedding_count"] = 1

    return track_id


# ============================================================
# UPDATE TRACK EMBEDDING PROTOTYPE
# ============================================================

def update_track(
    track,
    embedding,
    frame_index,
    timestamp
):

    track["last_seen_frame"] = frame_index
    track["last_seen_timestamp"] = timestamp

    track["observations"] += 1

    if embedding is None:
        return

    old_prototype = track["prototype"]

    if old_prototype is None:

        track["prototype"] = embedding.copy()

        track["embedding_count"] = 1

        return

    # Running average of embeddings.
    count = track["embedding_count"]

    updated = (
        old_prototype * count + embedding
    ) / (count + 1)

    updated = normalize_embedding(updated)

    if updated is not None:

        track["prototype"] = updated

        track["embedding_count"] = count + 1


# ============================================================
# APPEARANCE MATCHING
# ============================================================

def match_detections_to_tracks(
    tracks,
    frame_embeddings
):

    track_ids = [
        track_id
        for track_id, track in tracks.items()
        if track["prototype"] is not None
    ]

    valid_detection_indices = [
        index
        for index, item in enumerate(frame_embeddings)
        if item["embedding"] is not None
    ]

    if not track_ids or not valid_detection_indices:

        return {}, {}

    cost_matrix = np.full(
        (
            len(track_ids),
            len(valid_detection_indices)
        ),
        INVALID_COST,
        dtype=np.float32
    )

    best_scores = {}
    best_track_indices = {}

    for column, detection_index in enumerate(
        valid_detection_indices
    ):

        embedding = frame_embeddings[
            detection_index
        ]["embedding"]

        scores = []

        for row, track_id in enumerate(track_ids):

            prototype = tracks[track_id]["prototype"]

            score = cosine_similarity(
                embedding,
                prototype
            )

            scores.append((score, row))

        scores.sort(
            key=lambda item: item[0],
            reverse=True
        )

        best_score, best_row = scores[0]

        second_score = (
            scores[1][0]
            if len(scores) > 1
            else -1.0
        )

        margin = best_score - second_score

        best_scores[detection_index] = {
            "best_similarity": float(best_score),
            "second_similarity": float(second_score),
            "margin": float(margin)
        }

        # Reject uncertain matches.
        if best_score < MIN_SIMILARITY:
            continue

        if margin < MIN_AMBIGUITY_MARGIN:
            continue

        # Only the best candidate is eligible.
        # This prevents a detection from being assigned
        # to a weaker identity merely to fill a match.
        cost_matrix[best_row, column] = 1.0 - best_score

        best_track_indices[detection_index] = best_row

    row_indices, column_indices = linear_sum_assignment(
        cost_matrix
    )

    assignments = {}

    for row, column in zip(row_indices, column_indices):

        if cost_matrix[row, column] >= INVALID_COST:
            continue

        detection_index = valid_detection_indices[column]

        # Ensure the assigned track is the best candidate.
        if best_track_indices.get(detection_index) != row:
            continue

        assignments[detection_index] = {
            "track_id": track_ids[row],
            "similarity": float(
                1.0 - cost_matrix[row, column]
            )
        }

    return assignments, best_scores


# ============================================================
# MAIN TRACKING PROCESS
# ============================================================

def track_faces(detection_frames):

    tracks = {}

    tracked_frames = []

    total_embedding_success = 0
    total_embedding_failures = 0

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    detector, recognizer = load_models()

    total_frames = len(detection_frames)

    print("\nStarting SFace appearance tracking...")
    print("Detection frames:", total_frames)
    print("Minimum similarity:", MIN_SIMILARITY)
    print("Minimum ambiguity margin:", MIN_AMBIGUITY_MARGIN)

    for frame_number, detection_data in enumerate(
        detection_frames,
        start=1
    ):

        frame_index = int(
            detection_data["frame_index"]
        )

        timestamp = float(
            detection_data["timestamp_seconds"]
        )

        faces = detection_data.get("faces", [])

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success:

            print(
                f"WARNING: Could not read frame "
                f"{frame_index}"
            )

            continue

        frame_embeddings = []

        # --------------------------------------------
        # Extract embeddings for every detected face.
        # --------------------------------------------

        for face in faces:

            bbox = face["bbox"]

            confidence = float(
                face["confidence"]
            )

            crop = create_face_crop(
                frame,
                bbox
            )

            if crop is None:

                embedding = None
                status = "Invalid crop"

            else:

                embedding, status = extract_embedding(
                    crop,
                    detector,
                    recognizer
                )

            if embedding is not None:
                total_embedding_success += 1
            else:
                total_embedding_failures += 1

            frame_embeddings.append({

                "bbox": bbox,

                "confidence": confidence,

                "embedding": embedding,

                "embedding_status": status
            })

        # --------------------------------------------
        # Match current faces against existing tracks.
        # --------------------------------------------

        assignments, score_details = (
            match_detections_to_tracks(
                tracks,
                frame_embeddings
            )
        )

        tracked_faces = []

        # --------------------------------------------
        # Update matched tracks or create new tracks.
        # --------------------------------------------

        for detection_index, item in enumerate(
            frame_embeddings
        ):

            embedding = item["embedding"]

            bbox = item["bbox"]

            confidence = item["confidence"]

            assignment = assignments.get(
                detection_index
            )

            similarity = None

            if assignment is not None:

                track_id = assignment["track_id"]

                similarity = assignment["similarity"]

                update_track(
                    tracks[track_id],
                    embedding,
                    frame_index,
                    timestamp
                )

            else:

                track_id = create_track(
                    tracks,
                    embedding,
                    frame_index,
                    timestamp,
                    bbox,
                    confidence,
                    item["embedding_status"]
                )

            score_info = score_details.get(
                detection_index,
                {}
            )

            tracked_faces.append({

                "track_id": track_id,

                "bbox": [
                    round(float(value), 2)
                    for value in bbox
                ],

                "confidence": confidence,

                "embedding_status": item[
                    "embedding_status"
                ],

                "similarity": (
                    round(similarity, 5)
                    if similarity is not None
                    else None
                ),

                "best_candidate_similarity": (
                    round(
                        score_info["best_similarity"],
                        5
                    )
                    if score_info
                    else None
                ),

                "candidate_margin": (
                    round(
                        score_info["margin"],
                        5
                    )
                    if score_info
                    else None
                )
            })

        tracked_frames.append({

            "frame_index": frame_index,

            "timestamp_seconds": timestamp,

            "faces": tracked_faces
        })

        if (
            frame_number == 1
            or frame_number % 100 == 0
            or frame_number == total_frames
        ):

            print(
                f"Processed {frame_number}/{total_frames} "
                f"| Tracks: {len(tracks)} "
                f"| Faces: {len(frame_embeddings)}"
            )

    cap.release()

    statistics = {

        "successful_embeddings": total_embedding_success,

        "failed_embeddings": total_embedding_failures
    }

    return tracks, tracked_frames, statistics


# ============================================================
# TRACK COLORS
# ============================================================

def track_color(track_id):

    digest = hashlib.md5(
        track_id.encode("utf-8")
    ).digest()

    return (
        60 + digest[0] % 196,
        60 + digest[1] % 196,
        60 + digest[2] % 196
    )


# ============================================================
# CREATE TRACKING PREVIEW
# ============================================================

def create_tracked_preview(tracked_frames):

    PREVIEW_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    preview_frames = [

        item for item in tracked_frames

        if item["timestamp_seconds"]
        <= PREVIEW_DURATION_SECONDS
    ]

    if not preview_frames:
        raise RuntimeError("No frames available for preview.")

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video.")

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    writer = cv2.VideoWriter(

        str(PREVIEW_PATH),

        cv2.VideoWriter_fourcc(*"mp4v"),

        PREVIEW_FPS,

        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            "Could not create SFace tracking preview."
        )

    for frame_data in preview_frames:

        frame_index = int(
            frame_data["frame_index"]
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success:
            continue

        for face in frame_data["faces"]:

            track_id = face["track_id"]

            x1, y1, x2, y2 = map(
                int,
                face["bbox"]
            )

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

        timestamp = float(
            frame_data["timestamp_seconds"]
        )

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

    return PREVIEW_PATH


# ============================================================
# SAVE RESULTS AND REPORT
# ============================================================

def save_results(
    tracks,
    tracked_frames,
    statistics,
    elapsed_seconds
):

    SFACE_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    track_summary = {}

    for track_id, track in tracks.items():

        track_summary[track_id] = {

            "first_seen_frame": track[
                "first_seen_frame"
            ],

            "last_seen_frame": track[
                "last_seen_frame"
            ],

            "first_seen_timestamp": track[
                "first_seen_timestamp"
            ],

            "last_seen_timestamp": track[
                "last_seen_timestamp"
            ],

            "observations": track[
                "observations"
            ],

            "embedding_count": track[
                "embedding_count"
            ]
        }

    output_data = {

        "stage": "Stage 4 - SFace Face Tracking",

        "tracking_method": (
            "SFace appearance embeddings + "
            "cosine similarity + "
            "Hungarian assignment"
        ),

        "alignment_model": "YuNet",

        "similarity_threshold": MIN_SIMILARITY,

        "ambiguity_margin": MIN_AMBIGUITY_MARGIN,

        "tracked_frames": tracked_frames,

        "tracks": track_summary
    }

    with open(
        TRACKED_JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            indent=2
        )

    report = {

        "stage": "Stage 4 - SFace Face Tracking",

        "status": "COMPLETED",

        "input_detections": str(DETECTIONS_PATH),

        "tracked_faces_file": str(
            TRACKED_JSON_PATH
        ),

        "preview_file": str(PREVIEW_PATH),

        "sampled_frame_count": len(
            tracked_frames
        ),

        "unique_track_count": len(tracks),

        "total_track_observations": sum(
            track["observations"]
            for track in tracks.values()
        ),

        "successful_embeddings": statistics[
            "successful_embeddings"
        ],

        "failed_embeddings": statistics[
            "failed_embeddings"
        ],

        "similarity_threshold": MIN_SIMILARITY,

        "ambiguity_margin": MIN_AMBIGUITY_MARGIN,

        "elapsed_seconds": round(
            elapsed_seconds,
            2
        ),

        "tracks": track_summary
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2
        )

    return TRACKED_JSON_PATH, REPORT_PATH


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STAGE 4: SFACE APPEARANCE-BASED FACE TRACKING")
    print("=" * 65)

    start_time = time.time()

    for path in [
        VIDEO_PATH,
        DETECTIONS_PATH,
        YUNET_PATH,
        SFACE_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

    print("\nLoading existing S3FD detections...")

    detection_frames = load_detections()

    print(
        "Detection frames:",
        len(detection_frames)
    )

    print("\nExtracting embeddings and matching faces...")

    tracks, tracked_frames, statistics = track_faces(
        detection_frames
    )

    elapsed_seconds = time.time() - start_time

    print("\nSaving SFace tracking results...")

    tracked_json_path, report_path = save_results(
        tracks,
        tracked_frames,
        statistics,
        elapsed_seconds
    )

    print("\nGenerating tracking preview...")

    preview_path = create_tracked_preview(
        tracked_frames
    )

    print("\n" + "=" * 65)
    print("STAGE 4 SFACE TRACKING COMPLETED")
    print("=" * 65)

    print("Unique face tracks:", len(tracks))

    print(
        "Total observations:",
        sum(
            track["observations"]
            for track in tracks.values()
        )
    )

    print(
        "Successful embeddings:",
        statistics["successful_embeddings"]
    )

    print(
        "Failed embeddings:",
        statistics["failed_embeddings"]
    )

    print(
        "Elapsed time:",
        round(elapsed_seconds, 2),
        "seconds"
    )

    print("\nTracked faces JSON:", tracked_json_path)

    print("Tracking report:", report_path)

    print("Preview:", preview_path)


if __name__ == "__main__":
    main()
