import cv2
import json
import os
import shutil
import subprocess

# --------------------------------------------------
# Configuration
# --------------------------------------------------
BASE_DIR = r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test"

VIDEO_PATH = (
    r"D:\BlockTxm_MultiMeeting\data\recordings"
    r"\webcamevideoFolder\webcameonVideo.mp4"
)

JSON_PATH = os.path.join(
    BASE_DIR, "output", "predictions",
    "talknet_predictions_0_600s.json"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output", "annotated_video")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEMP_VIDEO = os.path.join(OUTPUT_DIR, "silent_0_60s.mp4")
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR, "talknet_annotated_0_60s.mp4"
)

DURATION_SECONDS = 60

# --------------------------------------------------
# Validate files and load predictions
# --------------------------------------------------
for path in [VIDEO_PATH, JSON_PATH]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    prediction_data = json.load(f)

frames_data = prediction_data["frames"]

predictions = {
    item["frame_number"]: item
    for item in frames_data
}

print("Loaded prediction frames:", len(predictions))

# --------------------------------------------------
# Open original video
# --------------------------------------------------
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open original video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = min(
    int(DURATION_SECONDS * fps),
    int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
)

print(f"Video FPS: {fps}")
print(f"Resolution: {width}x{height}")
print(f"Frames to annotate: {total_frames}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    TEMP_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create annotated video.")

# --------------------------------------------------
# Draw predictions on original frames
# --------------------------------------------------
frame_number = 0

while frame_number < total_frames:
    ret, frame = cap.read()

    if not ret:
        break

    prediction = predictions.get(frame_number)

    timestamp = frame_number / fps
    speaking_count = 0

    if prediction:
        timestamp = prediction["timestamp_seconds"]

        for face in prediction["faces"]:
            track_id = face["track_id"]
            score = face["raw_score"]
            speaking = face["speaking"]

            if speaking:
                speaking_count += 1
                color = (0, 220, 0)       # Green
                status = "SPEAKING"
            else:
                color = (0, 0, 220)       # Red
                status = "NOT SPEAKING"

            x1 = max(0, min(width - 1, int(face["x1"])))
            y1 = max(0, min(height - 1, int(face["y1"])))
            x2 = max(0, min(width - 1, int(face["x2"])))
            y2 = max(0, min(height - 1, int(face["y2"])))

            if x2 <= x1 or y2 <= y1:
                continue

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                color, 2
            )

            label = (
                f"Track {track_id} | {status} | "
                f"Score: {score:.2f}"
            )

            label_y = max(20, y1 - 8)

            cv2.putText(
                frame,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

    # Information panel
    panel_text = (
        f"Time: {timestamp:.2f}s | "
        f"Predicted speaking faces: {speaking_count}"
    )

    cv2.rectangle(
        frame, (0, 0), (width, 38),
        (25, 25, 25), -1
    )

    cv2.putText(
        frame,
        panel_text,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    writer.write(frame)
    frame_number += 1

    if frame_number % 300 == 0:
        print(f"Processed {frame_number}/{total_frames} frames")

cap.release()
writer.release()

print("\nAnnotated silent video created:")
print(TEMP_VIDEO)

# --------------------------------------------------
# Add original audio using FFmpeg
# --------------------------------------------------
ffmpeg = shutil.which("ffmpeg")

if not ffmpeg:
    raise RuntimeError(
        "FFmpeg not found. Set its bin directory in PATH "
        "and run this script again."
    )

command = [
    ffmpeg,
    "-y",
    "-i", TEMP_VIDEO,
    "-ss", "0",
    "-i", VIDEO_PATH,
    "-map", "0:v:0",
    "-map", "1:a:0?",
    "-c:v", "copy",
    "-c:a", "aac",
    "-b:a", "160k",
    "-t", str(DURATION_SECONDS),
    "-shortest",
    OUTPUT_VIDEO
]

print("\nAdding original audio...")
subprocess.run(command, check=True)

print("\nSUCCESS!")
print("Final annotated video:")
print(OUTPUT_VIDEO)
