import json
import csv
import os
from collections import defaultdict

BASE_DIR = r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test"

INPUT_JSON = os.path.join(
    BASE_DIR,
    "output",
    "predictions",
    "talknet_predictions_0_600s.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output",
    "timestamps"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "speaker_timestamps_0_600s.json"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "speaker_timestamps_0_600s.csv"
)

# Configuration
MAX_GAP_SECONDS = 0.3
MIN_SEGMENT_SECONDS = 0.4

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:06.3f}"
    )

# Load predictions
with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

fps = float(data["source_fps"])
frame_duration = 1.0 / fps

max_gap_frames = round(MAX_GAP_SECONDS * fps)

# Collect speaking predictions by track
track_frames = defaultdict(list)

for frame in data["frames"]:
    frame_number = frame["frame_number"]
    timestamp = frame["timestamp_seconds"]

    for face in frame["faces"]:
        if face["speaking"]:
            track_id = face["track_id"]

            track_frames[track_id].append({
                "frame_number": frame_number,
                "timestamp": timestamp,
                "raw_score": face["raw_score"]
            })

# Create continuous segments
all_segments = []

for track_id, records in track_frames.items():

    records.sort(key=lambda x: x["frame_number"])

    current_segment = [records[0]]

    for record in records[1:]:

        previous_frame = current_segment[-1]["frame_number"]

        gap = record["frame_number"] - previous_frame

        if gap <= max_gap_frames + 1:
            current_segment.append(record)

        else:
            all_segments.append(
                (track_id, current_segment)
            )
            current_segment = [record]

    all_segments.append((track_id, current_segment))

# Format output
results = []

for track_id, records in all_segments:

    start_seconds = records[0]["timestamp"]

    end_seconds = (
        records[-1]["timestamp"] + frame_duration
    )

    duration = end_seconds - start_seconds

    if duration < MIN_SEGMENT_SECONDS:
        continue

    scores = [r["raw_score"] for r in records]

    results.append({
        "track_id": track_id,
        "start_seconds": round(start_seconds, 3),
        "end_seconds": round(end_seconds, 3),
        "start_timestamp": format_timestamp(start_seconds),
        "end_timestamp": format_timestamp(end_seconds),
        "duration_seconds": round(duration, 3),
        "predicted_frames": len(records),
        "mean_raw_score": round(
            sum(scores) / len(scores), 3
        ),
        "max_raw_score": round(max(scores), 3)
    })

# Sort chronologically
results.sort(
    key=lambda x: (
        x["start_seconds"],
        x["track_id"]
    )
)

# Save JSON
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

# Save CSV
fieldnames = [
    "track_id",
    "start_seconds",
    "end_seconds",
    "start_timestamp",
    "end_timestamp",
    "duration_seconds",
    "predicted_frames",
    "mean_raw_score",
    "max_raw_score"
]

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )
    writer.writeheader()
    writer.writerows(results)

# Report
print("\n========== TIMESTAMP EXTRACTION ==========")
print("Source FPS:", fps)
print("Tracks with speaking predictions:", len(track_frames))
print("Total speaking intervals:", len(results))

print("\nFirst 20 intervals:\n")

for item in results[:20]:
    print(
        f"Track {item['track_id']:>3} | "
        f"{item['start_timestamp']} --> "
        f"{item['end_timestamp']} | "
        f"Duration: {item['duration_seconds']}s"
    )

print("\n========== OUTPUT FILES ==========")
print(OUTPUT_JSON)
print(OUTPUT_CSV)
