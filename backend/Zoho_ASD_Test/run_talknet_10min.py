import os
import sys
import json
import csv
import time
import traceback
from pathlib import Path
from collections import defaultdict

import torch
import cv2

# --------------------------------------------------
# Paths
# --------------------------------------------------

EXPERIMENT_ROOT = Path(
    r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test"
)

TALKNET_DIR = (
    EXPERIMENT_ROOT / "model" / "fast-asd" / "talknet"
)

VIDEO_PATH = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings\webcamevideoFolder\webcameonVideo.mp4"
)

OUTPUT_DIR = EXPERIMENT_ROOT / "output" / "predictions"
WORK_DIR = EXPERIMENT_ROOT / "output" / "talknet_work"
LOG_DIR = EXPERIMENT_ROOT / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "talknet_10min.log"

# --------------------------------------------------
# Configuration
# --------------------------------------------------

START_SECONDS = 0
END_SECONDS = 600

# --------------------------------------------------
# Validation
# --------------------------------------------------

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

checkpoint = TALKNET_DIR / "pretrain_TalkSet.model"
s3fd_checkpoint = (
    TALKNET_DIR / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
)

if not checkpoint.is_file():
    raise FileNotFoundError(f"TalkNet checkpoint not found: {checkpoint}")

if not s3fd_checkpoint.is_file():
    raise FileNotFoundError(f"S3FD checkpoint not found: {s3fd_checkpoint}")

# --------------------------------------------------
# Logging
# --------------------------------------------------

original_stdout = sys.stdout
original_stderr = sys.stderr
log_handle = open(LOG_FILE, "w", encoding="utf-8")

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

sys.stdout = Tee(sys.__stdout__, log_handle)
sys.stderr = Tee(sys.__stderr__, log_handle)

try:
    print("=" * 65)
    print("TALKNET ACTIVE SPEAKER DETECTION")
    print("=" * 65)

    print(f"Video: {VIDEO_PATH}")
    print(f"Start: {START_SECONDS} seconds")
    print(f"End: {END_SECONDS} seconds")
    print(f"Duration: {END_SECONDS - START_SECONDS} seconds")

    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This experiment is configured for GPU."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Get source FPS
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if source_fps <= 0:
        raise RuntimeError("Could not determine source video FPS.")

    print(f"Source FPS: {source_fps}")

    # --------------------------------------------------
    # Import TalkNet from its own repository directory.
    # This also makes the S3FD relative checkpoint path work.
    # --------------------------------------------------

    os.chdir(TALKNET_DIR)
    sys.path.insert(0, str(TALKNET_DIR))

    import demoTalkNet

    # Use a dedicated working directory.
    # demoTalkNet.main() deletes this directory at startup.
    demoTalkNet.save_path = str(WORK_DIR)

    demoTalkNet.pyaviPath = str(WORK_DIR / "pyavi")
    demoTalkNet.pyframesPath = str(WORK_DIR / "pyframes")
    demoTalkNet.pyworkPath = str(WORK_DIR / "pywork")
    demoTalkNet.pycropPath = str(WORK_DIR / "pycrop")

    demoTalkNet.videoFilePath = str(WORK_DIR / "pyavi" / "video.avi")
    demoTalkNet.audioFilePath = str(WORK_DIR / "pyavi" / "audio.wav")

    # --------------------------------------------------
    # Load models
    # --------------------------------------------------

    print("\nLoading TalkNet and S3FD...")
    start_time = time.time()

    model, detector = demoTalkNet.setup()

    print(
        f"Models loaded in {time.time() - start_time:.2f} seconds."
    )

    # --------------------------------------------------
    # Run first 10 minutes
    # --------------------------------------------------

    print("\nStarting 10-minute active speaker detection...")
    start_time = time.time()

    predictions = demoTalkNet.main(
        model,
        detector,
        str(VIDEO_PATH),
        start_seconds=START_SECONDS,
        end_seconds=END_SECONDS,
        return_visualization=False,
        face_boxes="",
        in_memory_threshold=0
    )

    elapsed = time.time() - start_time

    print(f"\nTalkNet processing completed in {elapsed / 60:.2f} minutes.")
    print(f"Frames with predictions: {len(predictions)}")

    # --------------------------------------------------
    # Export frame-level predictions
    # --------------------------------------------------

    json_path = OUTPUT_DIR / "talknet_predictions_0_600s.json"
    csv_path = OUTPUT_DIR / "talknet_predictions_0_600s.csv"
    summary_path = OUTPUT_DIR / "talknet_track_summary_0_600s.json"

    frame_records = []
    csv_rows = []
    track_stats = defaultdict(
        lambda: {
            "total_frames": 0,
            "speaking_frames": 0,
            "scores": []
        }
    )

    for frame_record in predictions:
        frame_number = int(frame_record["frame_number"])
        timestamp = frame_number / source_fps

        face_records = []

        for face in frame_record.get("faces", []):
            track_id = int(face["track_id"])
            score = float(face["raw_score"])
            speaking = bool(face["speaking"])

            record = {
                "track_id": track_id,
                "raw_score": score,
                "speaking": speaking,
                "x1": int(face["x1"]),
                "y1": int(face["y1"]),
                "x2": int(face["x2"]),
                "y2": int(face["y2"])
            }

            face_records.append(record)

            stats = track_stats[track_id]
            stats["total_frames"] += 1
            stats["speaking_frames"] += int(speaking)
            stats["scores"].append(score)

            csv_rows.append({
                "frame_number": frame_number,
                "timestamp_seconds": round(timestamp, 3),
                "timestamp_hms": (
                    f"{int(timestamp // 3600):02d}:"
                    f"{int((timestamp % 3600) // 60):02d}:"
                    f"{timestamp % 60:06.3f}"
                ),
                "track_id": track_id,
                "raw_score": score,
                "speaking": speaking,
                "x1": record["x1"],
                "y1": record["y1"],
                "x2": record["x2"],
                "y2": record["y2"]
            })

        frame_records.append({
            "frame_number": frame_number,
            "timestamp_seconds": round(timestamp, 3),
            "faces": face_records
        })

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "video": str(VIDEO_PATH),
                "start_seconds": START_SECONDS,
                "end_seconds": END_SECONDS,
                "source_fps": source_fps,
                "gpu": torch.cuda.get_device_name(0),
                "processing_seconds": round(elapsed, 2),
                "frames": frame_records
            },
            f,
            indent=2
        )

    columns = [
        "frame_number",
        "timestamp_seconds",
        "timestamp_hms",
        "track_id",
        "raw_score",
        "speaking",
        "x1",
        "y1",
        "x2",
        "y2"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_rows)

    # --------------------------------------------------
    # Track-level summary
    # --------------------------------------------------

    summary = []

    for track_id, stats in sorted(track_stats.items()):
        scores = stats["scores"]

        summary.append({
            "track_id": track_id,
            "total_frames": stats["total_frames"],
            "speaking_frames": stats["speaking_frames"],
            "speaking_percentage": round(
                100 * stats["speaking_frames"] /
                max(stats["total_frames"], 1),
                2
            ),
            "mean_raw_score": round(
                sum(scores) / max(len(scores), 1), 3
            ),
            "minimum_raw_score": round(min(scores), 3),
            "maximum_raw_score": round(max(scores), 3)
        })

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"Face tracks detected: {len(track_stats)}")
    print(f"Frame-level face records: {len(csv_rows)}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Track summary: {summary_path}")
    print(f"Log: {LOG_FILE}")

    print("\nTrack summary:")
    for item in summary:
        print(item)

except Exception:
    traceback.print_exc()
    raise

finally:
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    log_handle.close()

