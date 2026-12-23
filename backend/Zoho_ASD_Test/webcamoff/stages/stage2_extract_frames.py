import cv2
import json
from pathlib import Path

VIDEO_PATH = Path("input/meeting.mp4")
OUTPUT_DIR = Path("output/layouts/frames")
REPORT_PATH = Path("output/layouts/frame_extraction_report.json")

TEST_DURATION = 600.0
SAMPLE_FPS = 2.0


def main():
    print("\n========== STAGE 2: FRAME EXTRACTION ==========\n")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open meeting video.")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = total_frames / video_fps if video_fps else 0
    effective_duration = min(TEST_DURATION, duration)

    interval = 1.0 / SAMPLE_FPS

    timestamps = []
    current_time = 0.0

    while current_time < effective_duration:
        timestamps.append(round(current_time, 3))
        current_time += interval

    saved = []
    failed = []

    for index, timestamp in enumerate(timestamps):
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

        success, frame = cap.read()

        if not success or frame is None:
            failed.append(timestamp)
            continue

        filename = f"frame_{timestamp:07.3f}.jpg"
        output_path = OUTPUT_DIR / filename

        if not cv2.imwrite(str(output_path), frame):
            failed.append(timestamp)
            continue

        saved.append({
            "timestamp": timestamp,
            "frame_index": index,
            "path": str(output_path).replace("\\", "/"),
            "width": width,
            "height": height
        })

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(timestamps)} frames"
            )

    cap.release()

    report = {
        "video": str(VIDEO_PATH),
        "video_fps": video_fps,
        "width": width,
        "height": height,
        "video_duration_seconds": duration,
        "test_duration_seconds": effective_duration,
        "sampling_fps": SAMPLE_FPS,
        "expected_frames": len(timestamps),
        "saved_frames": len(saved),
        "failed_frames": failed,
        "frames": saved
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n========== STAGE 2 RESULTS ==========")
    print("Video FPS:", video_fps)
    print("Resolution:", f"{width}x{height}")
    print("Video duration:", round(duration, 2))
    print("Sampling rate:", SAMPLE_FPS)
    print("Expected frames:", len(timestamps))
    print("Saved frames:", len(saved))
    print("Failed frames:", len(failed))
    print("Frame directory:", OUTPUT_DIR.resolve())
    print("Report:", REPORT_PATH.resolve())

    if not saved:
        raise RuntimeError("No frames were extracted.")

    print("\nSTAGE 2 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
