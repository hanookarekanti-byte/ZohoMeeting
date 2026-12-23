import cv2
import json
from pathlib import Path

FRAME_DIR = Path("output/layouts/frames")
OUTPUT_DIR = Path("output/validation/participant_boxes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_TIMES = [0, 10, 30, 60, 90, 120, 180, 240, 300, 420, 590]

def detect_rectangles(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = image.shape[:2]
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 12000 or area > width * height * 0.75:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < 100 or h < 65:
            continue

        aspect_ratio = w / float(h)

        if not 0.65 <= aspect_ratio <= 2.8:
            continue

        rectangle_area = w * h
        fill_ratio = area / float(rectangle_area)

        if fill_ratio < 0.45:
            continue

        candidates.append((x, y, w, h, area))

    # Remove heavily overlapping duplicate candidates.
    candidates.sort(key=lambda item: item[2] * item[3], reverse=True)
    selected = []

    for candidate in candidates:
        x, y, w, h, area = candidate
        duplicate = False

        for sx, sy, sw, sh, _ in selected:
            intersection_x = max(0, min(x + w, sx + sw) - max(x, sx))
            intersection_y = max(0, min(y + h, sy + sh) - max(y, sy))
            intersection = intersection_x * intersection_y

            smaller_area = min(w * h, sw * sh)

            if smaller_area > 0 and intersection / smaller_area > 0.70:
                duplicate = True
                break

        if not duplicate:
            selected.append(candidate)

    return selected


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

    boxes = detect_rectangles(image)

    for index, (x, y, w, h, _) in enumerate(boxes, start=1):
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)

        label_y = max(30, y - 8)
        cv2.putText(
            image,
            f"Candidate {index}",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.rectangle(image, (10, 10), (440, 65), (0, 0, 0), -1)
    cv2.putText(
        image,
        f"Time: {timestamp}s | Candidates: {len(boxes)}",
        (20, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )

    output_path = OUTPUT_DIR / f"boxes_{timestamp:03d}s.jpg"
    cv2.imwrite(str(output_path), image)

    report.append({
        "timestamp": timestamp,
        "candidate_count": len(boxes),
        "boxes": [
            {"x": x, "y": y, "width": w, "height": h}
            for x, y, w, h, _ in boxes
        ]
    })

    print(f"{timestamp}s: {len(boxes)} candidates -> {output_path}")

with open(OUTPUT_DIR / "bounding_box_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nSTAGE 4 COMPLETE")
print(f"Annotated images: {OUTPUT_DIR}")
print(f"Report: {OUTPUT_DIR / 'bounding_box_report.json'}")
