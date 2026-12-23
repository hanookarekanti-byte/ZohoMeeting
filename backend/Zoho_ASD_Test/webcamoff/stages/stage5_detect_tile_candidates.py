import cv2
import json
from pathlib import Path

from stages.tile_candidates import (
    detect_tile_candidates as _detect_tile_candidates,
    intersection_ratio as _intersection_ratio,
)

FRAME_DIR = Path("output/layouts/frames")
OUTPUT_DIR = Path("output/validation/stage5_tile_detection")

ANNOTATED_DIR = OUTPUT_DIR / "annotated"
EDGE_DIR = OUTPUT_DIR / "edges"
CLOSED_DIR = OUTPUT_DIR / "closed_edges"

for folder in [ANNOTATED_DIR, EDGE_DIR, CLOSED_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

SAMPLE_TIMES = [0, 10, 30, 60, 90, 120, 180, 240, 300, 420, 590]


def detect_tile_candidates(image):
    return _detect_tile_candidates(cv2, image)


def intersection_ratio(a, b):
    return _intersection_ratio(a, b)


report = []

for timestamp in SAMPLE_TIMES:
    frame_path = FRAME_DIR / f"frame_{timestamp:07.3f}.jpg"

    if not frame_path.exists():
        print(f"Missing frame: {frame_path}")
        continue

    image = cv2.imread(str(frame_path))

    if image is None:
        print(f"Could not read: {frame_path}")
        continue

    boxes, edges, closed = detect_tile_candidates(image)

    annotated = image.copy()

    for index, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            annotated,
            f"Tile candidate {index}",
            (x, max(25, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.rectangle(
        annotated,
        (10, 10),
        (500, 65),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated,
        f"Time: {timestamp}s | Candidates: {len(boxes)}",
        (20, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    annotated_path = ANNOTATED_DIR / f"tiles_{timestamp:03d}s.jpg"
    edge_path = EDGE_DIR / f"edges_{timestamp:03d}s.jpg"
    closed_path = CLOSED_DIR / f"closed_{timestamp:03d}s.jpg"

    cv2.imwrite(str(annotated_path), annotated)
    cv2.imwrite(str(edge_path), edges)
    cv2.imwrite(str(closed_path), closed)

    report.append({
        "timestamp": timestamp,
        "candidate_count": len(boxes),
        "boxes": [
            {
                "x": x,
                "y": y,
                "width": w,
                "height": h
            }
            for x, y, w, h in boxes
        ]
    })

    print(
        f"{timestamp}s: {len(boxes)} candidates | "
        f"{annotated_path}"
    )

report_path = OUTPUT_DIR / "tile_detection_report.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nSTAGE 5 DIAGNOSTIC COMPLETE")
print(f"Annotated: {ANNOTATED_DIR}")
print(f"Edge maps: {EDGE_DIR}")
print(f"Closed edges: {CLOSED_DIR}")
print(f"Report: {report_path}")
