import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import torch

from config import PROJECT_DIR, VIDEO_PATH, OUTPUT_DIR


# ---------------------------------------------------------
# STAGE 3 CONFIGURATION
# ---------------------------------------------------------

TALKNET_ROOT = (
    PROJECT_DIR.parent
    / "model"
    / "fast-asd"
    / "talknet"
)

CONFIDENCE_THRESHOLD = 0.9
FACE_DETECTION_SCALE = 0.25
DETECTION_FPS = 5.0

WORKING_DIR = OUTPUT_DIR / "working"
REPORT_DIR = OUTPUT_DIR / "reports"

DETECTIONS_FILE = WORKING_DIR / "face_detections.json"
REPORT_FILE = REPORT_DIR / "stage3_detection_report.json"


# ---------------------------------------------------------
# INITIALIZE EXISTING S3FD MODEL
# ---------------------------------------------------------

def initialize_s3fd():

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Stage 3 requires GPU inference."
        )

    gpu_name = torch.cuda.get_device_name(0)

    print(f"GPU detected: {gpu_name}")
    print("Loading existing S3FD model...")

    if not TALKNET_ROOT.exists():
        raise FileNotFoundError(
            f"TalkNet directory not found: {TALKNET_ROOT}"
        )

    checkpoint_path = (
        TALKNET_ROOT
        / "model"
        / "faceDetector"
        / "s3fd"
        / "sfd_face.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"S3FD checkpoint not found: {checkpoint_path}"
        )

    original_cwd = Path.cwd()

    try:
        # The original S3FD implementation uses a relative
        # checkpoint path. Initialize it from TalkNet's directory.
        os.chdir(TALKNET_ROOT)

        talknet_root_string = str(TALKNET_ROOT)

        if talknet_root_string not in sys.path:
            sys.path.insert(0, talknet_root_string)

        from model.faceDetector.s3fd import S3FD

        detector = S3FD(device="cuda")

    finally:
        os.chdir(original_cwd)

    print("S3FD model loaded successfully on CUDA.")

    return detector, gpu_name


# ---------------------------------------------------------
# STAGE 3: FACE DETECTION
# ---------------------------------------------------------

def run_face_detection(selection_report):

    print("\n" + "=" * 60)
    print("STAGE 3: S3FD FACE DETECTION")
    print("=" * 60)

    start_seconds = float(
        selection_report["selected_start_seconds"]
    )

    end_seconds = float(
        selection_report["selected_end_seconds"]
    )

    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Invalid selected video time window.")

    if not Path(VIDEO_PATH).exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Open video and inspect metadata
    # -----------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if fps <= 0:
            raise RuntimeError("Invalid video FPS.")

        # For a 30 FPS video, this gives a stride of 6.
        detection_stride = int(
            round(fps / DETECTION_FPS)
        )

        if detection_stride < 1:
            raise RuntimeError(
                "Video FPS is too low for the requested detection rate."
            )

        actual_detection_fps = fps / detection_stride

        first_frame = math.ceil(
            start_seconds * fps
        )

        print(f"Video FPS: {fps}")
        print(f"Video resolution: {width}x{height}")
        print(f"Total video frames: {total_frames}")

        print(f"Selected start: {start_seconds:.3f}s")
        print(f"Selected end: {end_seconds:.3f}s")

        print(f"Detection stride: {detection_stride}")
        print(
            f"Actual detection FPS: {actual_detection_fps:.3f}"
        )

        # Seek to the first frame in the selected interval.
        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            first_frame
        )

        # -------------------------------------------------
        # Initialize S3FD on GPU
        # -------------------------------------------------

        detector, gpu_name = initialize_s3fd()

        # -------------------------------------------------
        # Process selected frames
        # -------------------------------------------------

        detections = []

        decoded_frames = 0
        processed_frames = 0
        total_faces = 0

        start_time = time.time()

        print("\nStarting face detection...\n")

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_index = first_frame + decoded_frames
            decoded_frames += 1

            timestamp = frame_index / fps

            # Never process frames outside the selected window.
            if timestamp >= end_seconds:
                break

            if timestamp < start_seconds:
                continue

            # Process one frame every detection_stride frames.
            if (frame_index - first_frame) % detection_stride != 0:
                continue

            # Original TalkNet implementation expects RGB.
            image_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Existing TalkNet S3FD detector.
            bboxes = detector.detect_faces(
                image_rgb,
                conf_th=CONFIDENCE_THRESHOLD,
                scales=[FACE_DETECTION_SCALE]
            )

            frame_faces = []

            for bbox in bboxes:

                face = {
                    "bbox": [
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3])
                    ],
                    "confidence": float(bbox[4])
                }

                frame_faces.append(face)

            detections.append({
                "frame_index": frame_index,
                "timestamp_seconds": round(timestamp, 6),
                "faces": frame_faces
            })

            processed_frames += 1
            total_faces += len(frame_faces)

            # Progress display
            if processed_frames % 100 == 0:

                elapsed = time.time() - start_time

                print(
                    f"Processed: {processed_frames} frames | "
                    f"Faces: {total_faces} | "
                    f"Elapsed: {elapsed:.1f}s"
                )

        elapsed_seconds = time.time() - start_time

    finally:
        cap.release()

    # -----------------------------------------------------
    # Save face detection results
    # -----------------------------------------------------

    output_data = {
        "stage": "Stage 3 - S3FD Face Detection",
        "video_path": str(VIDEO_PATH),
        "selected_start_seconds": start_seconds,
        "selected_end_seconds": end_seconds,
        "detection_fps_requested": DETECTION_FPS,
        "detection_fps_actual": actual_detection_fps,
        "detection_stride": detection_stride,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "face_detection_scale": FACE_DETECTION_SCALE,
        "gpu": gpu_name,
        "processed_frame_count": processed_frames,
        "total_face_detections": total_faces,
        "detections": detections
    }

    with open(
        DETECTIONS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # Save Stage 3 report
    # -----------------------------------------------------

    report = {
        "stage": "Stage 3 - S3FD Face Detection",
        "status": "PASSED",
        "video_path": str(VIDEO_PATH),
        "selected_start_seconds": start_seconds,
        "selected_end_seconds": end_seconds,
        "selected_duration_seconds": end_seconds - start_seconds,
        "video_fps": fps,
        "video_width": width,
        "video_height": height,
        "detection_fps_requested": DETECTION_FPS,
        "detection_fps_actual": actual_detection_fps,
        "detection_stride": detection_stride,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "face_detection_scale": FACE_DETECTION_SCALE,
        "gpu": gpu_name,
        "processed_frame_count": processed_frames,
        "total_face_detections": total_faces,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "detections_file": str(DETECTIONS_FILE),
        "report_file": str(REPORT_FILE)
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("STAGE 3 COMPLETED")
    print("=" * 60)

    print(f"Processed frames: {processed_frames}")
    print(f"Total face detections: {total_faces}")
    print(f"Elapsed time: {elapsed_seconds:.2f} seconds")

    print(f"\nDetections saved: {DETECTIONS_FILE}")
    print(f"Report saved: {REPORT_FILE}")

    return report