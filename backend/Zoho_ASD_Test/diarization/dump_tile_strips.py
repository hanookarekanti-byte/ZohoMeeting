from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS_DIR = Path(__file__).resolve().parent / "diagnostics"
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

import identify_speaker_names as mapping


DEFAULT_TIMES = "5,60,120,300,600,900,1200,1500"
MOTION_FRAME_COUNT = 10
MOTION_WINDOW_SECONDS = 2.0


def parse_times(value: str) -> list[int]:
    try:
        times = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Times must be comma-separated non-negative integers."
        ) from exc

    if not times or any(second < 0 for second in times):
        raise argparse.ArgumentTypeError(
            "Times must be comma-separated non-negative integers."
        )
    if len(set(times)) != len(times):
        raise argparse.ArgumentTypeError("Times must not contain duplicates.")
    return times


def compute_motion_score(
    frames: list[np.ndarray],
    tile: dict[str, int],
) -> float:
    if len(frames) != MOTION_FRAME_COUNT:
        raise ValueError(
            f"Expected {MOTION_FRAME_COUNT} frames, received {len(frames)}."
        )

    x1, y1, x2, y2 = (
        tile["x1"],
        tile["y1"],
        tile["x2"],
        tile["y2"],
    )
    crops = [frame[y1:y2, x1:x2] for frame in frames]
    if any(crop.size == 0 for crop in crops):
        raise ValueError("Tile box does not overlap the sampled frames.")
    if any(crop.shape != crops[0].shape for crop in crops[1:]):
        raise ValueError("Tile dimensions changed between sampled frames.")

    pair_scores = [
        np.abs(current.astype(np.int16) - previous.astype(np.int16)).mean()
        for previous, current in zip(crops, crops[1:])
    ]
    return float(np.mean(pair_scores))


def dump_tile_strips(
    video_path: Path,
    times: list[int],
    diagnostics_dir: Path,
    ocr: Any,
) -> None:
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps > 0 and frame_count > 0:
            duration_seconds = (frame_count - 1) / fps
            if any(
                second + MOTION_WINDOW_SECONDS > duration_seconds
                for second in times
            ):
                raise ValueError(
                    "Each requested time must leave room for the full "
                    f"{MOTION_WINDOW_SECONDS:g}-second motion window."
                )

        for second in times:
            sampled_frames = []
            for frame_index in range(MOTION_FRAME_COUNT):
                timestamp = (
                    second
                    + MOTION_WINDOW_SECONDS
                    * frame_index
                    / (MOTION_FRAME_COUNT - 1)
                )
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(
                        f"Could not read a frame at {timestamp:.3f}s."
                    )
                sampled_frames.append(frame)

            frame = sampled_frames[0]
            tiles = mapping.detect_tiles(frame)
            time_dir = diagnostics_dir / f"t{second}"
            time_dir.mkdir(parents=True, exist_ok=True)

            full_frame_path = time_dir / "full_frame.jpg"
            if not cv2.imwrite(str(full_frame_path), frame):
                raise RuntimeError(f"Could not save full frame: {full_frame_path}")

            tile_report = []
            bottom_tile_edge = max(
                (tile["y2"] for tile in tiles),
                default=frame.shape[0],
            )
            for tile_index, tile in enumerate(tiles):
                crop_tile = tile
                bottom_gap = frame.shape[0] - tile["y2"]
                if (
                    # The label bar can sit just below the detector's last tile.
                    tile["y2"] == bottom_tile_edge
                    and 0 < bottom_gap <= frame.shape[0] * 0.05
                ):
                    crop_tile = dict(tile)
                    crop_tile["y2"] = frame.shape[0]
                    crop_tile["height"] = frame.shape[0] - tile["y1"]

                strip = mapping.crop_participant_label(frame, crop_tile)
                strip_path = time_dir / f"tile_{tile_index:02d}_name_strip.jpg"
                if strip is None:
                    raise RuntimeError(
                        f"Could not crop the name strip for tile {tile_index} "
                        f"at {second}s."
                    )
                if not cv2.imwrite(str(strip_path), strip):
                    raise RuntimeError(f"Could not save name strip: {strip_path}")

                ocr_result = mapping.ocr_one_tile(ocr, strip)
                name = ocr_result[0] if ocr_result is not None else None
                box = {
                    "x1": tile["x1"],
                    "y1": tile["y1"],
                    "x2": tile["x2"],
                    "y2": tile["y2"],
                }
                tile_report.append({
                    "tile_index": tile_index,
                    "name": name,
                    "box": box,
                    "area": tile["width"] * tile["height"],
                    "motion_score": compute_motion_score(sampled_frames, tile),
                })

            report_path = time_dir / "tile_report.json"
            temporary_path = time_dir / ".tile_report.json.tmp"
            try:
                temporary_path.write_text(
                    json.dumps(
                        {"time_seconds": second, "tiles": tile_report},
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                temporary_path.replace(report_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Save participant name strips and per-tile motion diagnostics."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--times", type=parse_times, default=parse_times(DEFAULT_TIMES))
    args = parser.parse_args()
    ocr_engine = mapping.initialize_ocr()
    dump_tile_strips(args.video, args.times, DIAGNOSTICS_DIR, ocr_engine)
    print(f"Tile diagnostics saved under: {DIAGNOSTICS_DIR}")
