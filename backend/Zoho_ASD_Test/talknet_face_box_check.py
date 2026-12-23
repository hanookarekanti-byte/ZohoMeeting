import argparse
import json
from pathlib import Path

import cv2


EXPERIMENT_ROOT = Path(r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test")
VIDEO_PATH = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings"
    r"\webcamevideoFolder\webcameonVideo.mp4"
)
PREDICTIONS_PATH = (
    EXPERIMENT_ROOT / "output" / "predictions" / "talknet_predictions_0_600s.json"
)
OUTPUT_PATH = EXPERIMENT_ROOT / "output" / "previews" / "talknet_face_box_check_0_60s.mp4"


def get_speaking(face):
    # Support common field names while keeping the prediction's own decision.
    value = face.get("speaking", face.get("is_speaking", False))
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def get_score(face):
    for key in ("raw_score", "score", "speaking_score", "probability"):
        value = face.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Visual QA for existing TalkNet face boxes; does not run YOLO or TalkNet."
    )
    parser.add_argument("--end-seconds", type=float, default=60.0)
    parser.add_argument("--video", type=Path, default=VIDEO_PATH)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    with args.predictions.open("r", encoding="utf-8") as f:
        data = json.load(f)

    fps = float(data["source_fps"])
    if fps <= 0:
        raise ValueError(f"Invalid source_fps: {fps}")

    frames = {
        int(item["frame_number"]): item
        for item in data.get("frames", [])
    }
    if not frames:
        raise ValueError("No frame predictions were found.")

    first_record = next(iter(data.get("frames", [])))
    first_faces = first_record.get("faces", [])
    if first_faces:
        print("Example face fields:", ", ".join(sorted(first_faces[0].keys())))
    else:
        print("Warning: first prediction record has no faces.")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if video_fps <= 0 or abs(video_fps - fps) > 0.01:
        cap.release()
        raise RuntimeError(
            f"Video FPS ({video_fps}) does not match prediction FPS ({fps})."
        )

    end_frame = min(round(args.end_seconds * fps), max(frames))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {args.output}")

    frame_number = 0
    total_faces = 0
    speaking_faces = 0
    frames_with_speakers = 0
    frames_missing_predictions = 0

    try:
        while frame_number <= end_frame:
            ok, frame = cap.read()
            if not ok:
                break

            prediction = frames.get(frame_number)
            if prediction is None:
                frames_missing_predictions += 1
            else:
                faces = prediction.get("faces", [])
                active_in_frame = 0
                for face in faces:
                    try:
                        x1 = max(0, min(width - 1, round(float(face["x1"]))))
                        y1 = max(0, min(height - 1, round(float(face["y1"]))))
                        x2 = max(0, min(width - 1, round(float(face["x2"]))))
                        y2 = max(0, min(height - 1, round(float(face["y2"]))))
                    except (KeyError, TypeError, ValueError):
                        continue

                    if x2 <= x1 or y2 <= y1:
                        continue

                    speaking = get_speaking(face)
                    track_id = face.get("track_id", "?")
                    score = get_score(face)
                    total_faces += 1
                    if speaking:
                        speaking_faces += 1
                        active_in_frame += 1
                        # Green = TalkNet says this face is speaking.
                        color = (0, 220, 0)
                        status = "SPEAKING"
                    else:
                        # Gray = face detected, not marked speaking.
                        color = (180, 180, 180)
                        status = "not speaking"

                    label = f"ID {track_id} | {status}"
                    if score is not None:
                        label += f" | score {score:.2f}"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    text_y = max(22, y1 - 8)
                    cv2.putText(
                        frame, label, (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                        cv2.LINE_AA,
                    )

                if active_in_frame:
                    frames_with_speakers += 1

            cv2.putText(
                frame,
                f"Time: {frame_number / fps:.2f}s | Green = TalkNet speaking",
                (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            frame_number += 1
    finally:
        cap.release()
        writer.release()

    print("\nFace-box visual check completed.")
    print(f"Video frames written: {frame_number}")
    print(f"Face boxes drawn: {total_faces}")
    print(f"Speaking face boxes: {speaking_faces}")
    print(f"Frames containing at least one speaking face: {frames_with_speakers}")
    print(f"Frames without prediction records: {frames_missing_predictions}")
    print(f"Preview video: {args.output}")
    print("Green boxes are TalkNet speaking faces; gray boxes are other detected faces.")


if __name__ == "__main__":
    main()
