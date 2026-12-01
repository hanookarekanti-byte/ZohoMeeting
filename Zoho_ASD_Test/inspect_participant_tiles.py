import cv2
import json
import os

BASE_DIR = r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test"

VIDEO_PATH = (
    r"D:\BlockTxm_MultiMeeting\data\recordings"
    r"\webcamevideoFolder\webcameonVideo.mp4"
)

JSON_PATH = os.path.join(
    BASE_DIR, "output", "predictions",
    "talknet_predictions_0_600s.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "output", "identity_inspection"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SAMPLE_TIMES = [0, 5, 10, 15, 20, 30, 45, 55]

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

predictions = {
    frame["frame_number"]: frame
    for frame in data["frames"]
}

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open source video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

for seconds in SAMPLE_TIMES:

    frame_number = round(seconds * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()

    if not ret:
        print(f"Could not read frame at {seconds}s")
        continue

    prediction = predictions.get(frame_number)

    if prediction:
        for face in prediction["faces"]:

            x1 = int(face["x1"])
            y1 = int(face["y1"])
            x2 = int(face["x2"])
            y2 = int(face["y2"])

            speaking = face["speaking"]
            track_id = face["track_id"]
            score = face["raw_score"]

            color = (0, 220, 0) if speaking else (0, 0, 220)

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), color, 2
            )

            label = f"Track {track_id} | {score:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(18, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

    cv2.rectangle(
        frame, (0, 0), (width, 38), (20, 20, 20), -1
    )

    cv2.putText(
        frame,
        f"Inspection time: {seconds}s",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"frame_{seconds:02d}s.jpg"
    )

    cv2.imwrite(output_path, frame)

    print(f"Saved: {output_path}")

cap.release()

print("\nInspection frames created successfully.")
