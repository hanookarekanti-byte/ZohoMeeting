import cv2
import json
import math
from pathlib import Path

REPORT_PATH = Path("output/layouts/frame_extraction_report.json")
FRAME_DIR = Path("output/layouts/frames")
OUTPUT_DIR = Path("output/layouts/contact_sheets")

COLUMNS = 5
ROWS = 4
CELL_WIDTH = 384
CELL_HEIGHT = 216
SAMPLE_INTERVAL = 10.0


def main():
    print("\n========== STAGE 3: LAYOUT INSPECTION ==========\n")

    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Report not found: {REPORT_PATH}")

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame_lookup = {
        round(item["timestamp"], 3): Path(item["path"])
        for item in report["frames"]
    }

    selected = []
    timestamp = 0.0

    while timestamp < 600.0:
        key = round(timestamp, 3)

        if key in frame_lookup:
            selected.append((key, frame_lookup[key]))

        timestamp += SAMPLE_INTERVAL

    per_sheet = COLUMNS * ROWS
    saved_sheets = []

    for sheet_number in range(
        math.ceil(len(selected) / per_sheet)
    ):
        batch = selected[
            sheet_number * per_sheet:
            (sheet_number + 1) * per_sheet
        ]

        sheet = 255 * (
            __import__("numpy").ones(
                (
                    ROWS * CELL_HEIGHT,
                    COLUMNS * CELL_WIDTH,
                    3
                ),
                dtype="uint8"
            )
        )

        for index, (timestamp, path) in enumerate(batch):
            frame = cv2.imread(str(path))

            if frame is None:
                print("Could not read:", path)
                continue

            thumbnail = cv2.resize(
                frame,
                (CELL_WIDTH, CELL_HEIGHT)
            )

            cv2.rectangle(
                thumbnail,
                (0, 0),
                (CELL_WIDTH - 1, 30),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                thumbnail,
                f"TIME: {timestamp:.1f} sec",
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            row = index // COLUMNS
            col = index % COLUMNS

            y = row * CELL_HEIGHT
            x = col * CELL_WIDTH

            sheet[
                y:y + CELL_HEIGHT,
                x:x + CELL_WIDTH
            ] = thumbnail

        output_path = (
            OUTPUT_DIR / f"layout_sheet_{sheet_number + 1}.jpg"
        )

        cv2.imwrite(str(output_path), sheet)
        saved_sheets.append(output_path)

        print("Saved:", output_path)

    print("\nFrames inspected:", len(selected))
    print("Contact sheets created:", len(saved_sheets))
    print("Output directory:", OUTPUT_DIR.resolve())
    print("\nSTAGE 3 CONTACT SHEETS CREATED")


if __name__ == "__main__":
    main()
