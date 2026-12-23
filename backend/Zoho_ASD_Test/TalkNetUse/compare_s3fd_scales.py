import json
import time
from pathlib import Path

import cv2
import torch

from config import VIDEO_PATH, OUTPUT_DIR
from stages.stage3_face_detection import initialize_s3fd


CONFIDENCE_THRESHOLD = 0.9
SCALES = [0.25, 0.5]
TIMESTAMPS = [182, 184, 186, 188, 190, 192, 194, 196, 198]

OUTPUT_FILE = (
    OUTPUT_DIR
    / "reports"
    / "stage3_scale_comparison.json"
)


def main():

    print("=" * 65)
    print("S3FD SCALE COMPARISON")
    print("=" * 65)

    detector, gpu_name = initialize_s3fd()

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    results = {
        "video": str(VIDEO_PATH),
        "gpu": gpu_name,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "scales": {},
    }

    for scale in SCALES:

        print(f"\nTesting scale: {scale}")

        scale_results = []
        total_time = 0.0
        total_faces = 0

        for timestamp in TIMESTAMPS:

            frame_index = round(timestamp * fps)

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

            success, frame = cap.read()

            if not success:
                print(f"Could not read frame at {timestamp}s")
                continue

            image_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            torch.cuda.synchronize()
            start = time.perf_counter()

            boxes = detector.detect_faces(
                image_rgb,
                conf_th=CONFIDENCE_THRESHOLD,
                scales=[scale]
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            total_time += elapsed
            total_faces += len(boxes)

            frame_faces = []

            for box in boxes:

                x1, y1, x2, y2, confidence = map(float, box)

                face = {
                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2)
                    ],
                    "width": round(x2 - x1, 2),
                    "height": round(y2 - y1, 2),
                    "confidence": round(confidence, 4)
                }

                frame_faces.append(face)

            frame_faces.sort(
                key=lambda item: (
                    item["width"] * item["height"]
                ),
                reverse=True
            )

            scale_results.append({
                "timestamp_seconds": timestamp,
                "frame_index": frame_index,
                "face_count": len(frame_faces),
                "faces": frame_faces,
                "inference_seconds": round(elapsed, 4)
            })

            print(
                f"{timestamp:>3}s | "
                f"Faces: {len(frame_faces):>2} | "
                f"Time: {elapsed:.3f}s"
            )

            for face in frame_faces:
                print(
                    f"    "
                    f"Size: {face['width']:.0f}x"
                    f"{face['height']:.0f} | "
                    f"Confidence: {face['confidence']:.3f}"
                )

        results["scales"][str(scale)] = {
            "total_faces": total_faces,
            "average_faces_per_frame": round(
                total_faces / max(len(scale_results), 1), 2
            ),
            "total_inference_seconds": round(total_time, 3),
            "average_inference_seconds": round(
                total_time / max(len(scale_results), 1), 4
            ),
            "frames": scale_results
        }

    cap.release()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 65)
    print("COMPARISON SUMMARY")
    print("=" * 65)

    for scale, data in results["scales"].items():

        print(
            f"Scale {scale}: "
            f"Total faces={data['total_faces']}, "
            f"Average/frame={data['average_faces_per_frame']}, "
            f"Average inference={data['average_inference_seconds']}s"
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
