
import json
import cv2
from pathlib import Path

VIDEO = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings\webcamevideoFolder\webcameonVideo.mp4"
)

REPORT = Path("output/reports/talknet_baseline_57_90.json")

OUTPUT = Path("output/validation/stage5_track_mapping")
OUTPUT.mkdir(parents=True, exist_ok=True)

FPS = 30.0

TARGET_TIMES = [60, 70, 79, 81.5, 85, 88.3]

with open(REPORT, "r", encoding="utf-8-sig") as f:
    report = json.load(f)

frames = {
    item["frame_number"]: item
    for item in report["frames"]
}

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open video")

for seconds in TARGET_TIMES:

    frame_number = round(seconds * FPS)

    if frame_number not in frames:
        print(f"Missing TalkNet frame at {seconds}s")
        continue

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, image = cap.read()

    if not success:
        print(f"Could not read video frame at {seconds}s")
        continue

    for face in frames[frame_number]["faces"]:

        x1 = int(face["x1"])
        y1 = int(face["y1"])
        x2 = int(face["x2"])
        y2 = int(face["y2"])

        track_id = face["track_id"]
        score = face["raw_score"]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0) if score >= 0 else (0, 0, 255),
            2
        )

        label = f"Track {track_id} | {score:.2f}"

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

    output_file = OUTPUT / f"tracks_{seconds:.1f}s.jpg"

    cv2.imwrite(str(output_file), image)

    print("Saved:", output_file)

cap.release()

print("\nVisual track mapping completed.")
