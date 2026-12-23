
import json
from pathlib import Path
from collections import defaultdict

FPS = 30.0

talknet_path = Path("output/reports/talknet_baseline_57_90.json")

whisper_path = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings\webcamevideoFolder\whisperx_output\segments.json"
)

with open(talknet_path, "r", encoding="utf-8-sig") as f:
    talknet = json.load(f)

with open(whisper_path, "r", encoding="utf-8-sig") as f:
    whisper = json.load(f)

frames = talknet["frames"]

print("========== WHISPERX - TALKNET ALIGNMENT ==========")

for segment in whisper:

    start = float(segment["start"])
    end = float(segment["end"])

    if start < 57 or end > 90:
        continue

    speaker = segment.get("speaker_id", "UNKNOWN")
    text = segment.get("text", "")

    scores = defaultdict(list)

    for frame in frames:

        # Use original video FPS, not talknet_fps metadata.
        timestamp = frame["frame_number"] / FPS

        if start <= timestamp <= end:

            for face in frame["faces"]:
                scores[face["track_id"]].append(
                    face["raw_score"]
                )

    ranked = []

    for track_id, values in scores.items():

        ranked.append({
            "track_id": track_id,
            "mean": sum(values) / len(values),
            "max": max(values),
            "positive_ratio": sum(v >= 0 for v in values) / len(values),
            "frames": len(values)
        })

    ranked.sort(key=lambda x: x["mean"], reverse=True)

    print("\n----------------------------------------")
    print(f"WhisperX: {speaker}")
    print(f"Time: {start:.3f} - {end:.3f}")
    print(f"Text: {text}")

    print("\nTop 5 TalkNet candidates:")

    for item in ranked[:5]:
        print(
            f"Track {item['track_id']:>2} | "
            f"Mean: {item['mean']:>7.3f} | "
            f"Max: {item['max']:>7.3f} | "
            f"Positive: {item['positive_ratio'] * 100:>5.1f}% | "
            f"Frames: {item['frames']}"
        )

print("\n========== ANALYSIS COMPLETE ==========")
