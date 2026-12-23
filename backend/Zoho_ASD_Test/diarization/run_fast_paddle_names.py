from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_ROOT.parent
OUTPUT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from diarization.time_format import format_timestamp


VIDEO_PATH = (
    PROJECT_ROOT
    / "data"
    / "recordings"
    / "webcamevideoFolder"
    / "webcameonVideo.mp4"
)
PREDICTIONS_PATH = (
    EXPERIMENT_ROOT / "output" / "predictions" / "talknet_predictions_0_600s.json"
)
TIMESTAMPS_PATH = (
    EXPERIMENT_ROOT / "output" / "timestamps" / "speaker_timestamps_0_600s.json"
)
OUTPUT_PATH = OUTPUT_DIR / "speaker_timestamps.json"
MIN_SINGLE_FRAME_OCR_CONFIDENCE = 0.80
LAYOUT_TOLERANCE_PIXELS = 12
LAYOUT_SAMPLE_FPS = 2.0
LARGE_FRAME_CHANGE_THRESHOLD = 35.0


def _cached_ocr_result(
    crop: Any,
    cache: dict[
        tuple[tuple[int, ...], str, bytes],
        tuple[str, float] | None,
    ],
    recognize: Callable[[Any], tuple[str, float] | None],
) -> tuple[tuple[str, float] | None, bool]:
    key = (
        tuple(crop.shape),
        str(crop.dtype),
        hashlib.sha256(crop.tobytes()).digest(),
    )
    if key in cache:
        return cache[key], True

    result = recognize(crop)
    cache[key] = result
    return result, False


def _confirmed_ocr_name(
    candidate_name: str | None,
    score: float,
    engine: str,
    easyocr_min_confidence: float | None,
) -> str | None:
    if not isinstance(candidate_name, str) or not candidate_name.strip():
        return None
    if not math.isfinite(score):
        return None

    if engine == "paddle":
        minimum = MIN_SINGLE_FRAME_OCR_CONFIDENCE
    elif engine == "easyocr":
        minimum = easyocr_min_confidence
    else:
        raise ValueError(f"Unsupported OCR engine: {engine}")

    if minimum is None or score < minimum:
        return None
    return candidate_name.strip()


def read_frame_at(capture: cv2.VideoCapture, timestamp: float) -> Any:
    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = capture.read()
    if not success:
        raise RuntimeError(f"Could not read the reference frame at {timestamp:.3f}s.")
    return frame


def read_frame_at_index(
    capture: cv2.VideoCapture,
    frame_number: int,
    current_frame_number: int,
) -> tuple[Any, int]:
    if frame_number <= current_frame_number:
        raise ValueError(
            "TalkNet frame numbers must be processed in strictly ascending order."
        )

    frame = None
    while current_frame_number < frame_number:
        success, frame = capture.read()
        if not success or frame is None:
            raise RuntimeError(
                f"Could not read TalkNet prediction frame {frame_number}."
            )
        current_frame_number += 1
    return frame, current_frame_number


def _ordered_tiles(tiles: list[dict]) -> list[dict]:
    return sorted(tiles, key=lambda tile: (tile["y1"], tile["x1"]))


def _is_speaking_prediction(prediction: dict[str, Any]) -> bool:
    value = prediction.get("speaking", False)
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes"}
    return bool(value)


def _is_large_single_tile_layout(
    tiles: list[dict],
    frame_shape: tuple[int, ...],
) -> bool:
    if len(tiles) != 1:
        return False
    height, width = frame_shape[:2]
    tile = tiles[0]
    tile_width = tile["x2"] - tile["x1"]
    tile_height = tile["y2"] - tile["y1"]
    return tile_width * tile_height >= width * height * 0.50


def _picture_in_picture_tile(
    frame_shape: tuple[int, ...],
    faces: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if len(faces) != 1:
        return None

    height, width = frame_shape[:2]
    try:
        x1, y1, x2, y2 = (
            float(faces[0][key])
            for key in ("x1", "y1", "x2", "y2")
        )
    except (KeyError, TypeError, ValueError):
        return None
    face_width = x2 - x1
    face_height = y2 - y1
    if face_width <= 0 or face_height <= 0:
        return None
    if (
        x1 < width * 0.75
        or x2 < width * 0.90
        or y1 > height * 0.12
        or y2 > height * 0.20
        or face_width > width * 0.15
        or face_height > height * 0.20
    ):
        return None

    tile_x1 = max(0, round(x1 - face_width * 1.5))
    tile_y1 = max(0, round(y1 - face_height * 0.5))
    tile_x2 = width - 1
    tile_y2 = min(height - 1, round(y2 + face_height * 0.25))
    return {
        "x1": tile_x1,
        "y1": tile_y1,
        "x2": tile_x2,
        "y2": tile_y2,
        "width": tile_x2 - tile_x1,
        "height": tile_y2 - tile_y1,
    }


def _speaker_tiles_for_layout(
    tiles: list[dict],
    frame_shape: tuple[int, ...],
    active_faces: list[dict[str, Any]],
) -> list[dict]:
    if not _is_large_single_tile_layout(tiles, frame_shape):
        return tiles
    picture_in_picture = _picture_in_picture_tile(frame_shape, active_faces)
    return [picture_in_picture] if picture_in_picture is not None else []


def _cluster_centers(values: list[float], tolerance: float) -> list[float]:
    groups: list[list[float]] = []
    for value in sorted(values):
        if not groups or value - groups[-1][-1] > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [sum(group) / len(group) for group in groups]


def _faces_near_timestamp(
    timestamp: float,
    frame_numbers: list[int],
    frame_times: list[float],
    predictions_by_frame: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    index = bisect_left(frame_times, timestamp)
    candidates = [
        position
        for position in (index - 1, index)
        if 0 <= position < len(frame_times)
    ]
    if not candidates:
        return []
    nearest = min(candidates, key=lambda position: abs(frame_times[position] - timestamp))
    if abs(frame_times[nearest] - timestamp) > 0.1:
        return []
    return predictions_by_frame[frame_numbers[nearest]]


def _face_inferred_gallery_tiles(
    frame: Any,
    faces: list[dict[str, Any]],
) -> list[dict] | None:
    height, width = frame.shape[:2]
    centers: list[tuple[float, float]] = []
    for face in faces:
        try:
            x1, y1, x2, y2 = (
                float(face[key])
                for key in ("x1", "y1", "x2", "y2")
            )
        except (KeyError, TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        if 0 <= center_x < width and 0 <= center_y < height:
            centers.append((center_x, center_y))

    if len(centers) < 8:
        return None

    row_centers = _cluster_centers(
        [center_y for _, center_y in centers],
        max(16.0, height * 0.08),
    )
    if not 2 <= len(row_centers) <= 6:
        return None

    faces_by_row: list[list[float]] = [[] for _ in row_centers]
    for center_x, center_y in centers:
        row_index = min(
            range(len(row_centers)),
            key=lambda index: abs(row_centers[index] - center_y),
        )
        faces_by_row[row_index].append(center_x)

    column_counts = [
        len(_cluster_centers(values, max(24.0, width * 0.10)))
        for values in faces_by_row
    ]
    column_count = max(column_counts, default=0)
    if not 3 <= column_count <= 6 or sum(count >= 3 for count in column_counts) < 2:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    column_activity = np.mean(gray, axis=0)
    row_activity = np.mean(gray, axis=1)
    column_threshold = max(4.0, float(column_activity.max()) * 0.04)
    row_threshold = max(4.0, float(row_activity.max()) * 0.04)
    active_columns = np.flatnonzero(column_activity >= column_threshold)
    active_rows = np.flatnonzero(row_activity >= row_threshold)
    if not len(active_columns) or not len(active_rows):
        return None

    left, right = int(active_columns[0]), int(active_columns[-1]) + 1
    top, bottom = int(active_rows[0]), int(active_rows[-1]) + 1
    if right <= left or bottom <= top:
        return None
    if any(not (left <= center_x < right and top <= center_y < bottom)
           for center_x, center_y in centers):
        return None

    cell_width = (right - left) / column_count
    cell_height = (bottom - top) / len(row_centers)
    if not 1.0 <= cell_width / cell_height <= 3.2:
        return None

    return [
        {
            "x1": round(left + column * cell_width),
            "y1": round(top + row * cell_height),
            "x2": round(left + (column + 1) * cell_width),
            "y2": round(top + (row + 1) * cell_height),
            "width": round(cell_width),
            "height": round(cell_height),
        }
        for row in range(len(row_centers))
        for column in range(column_count)
    ]


def _active_faces_near_timestamp(
    timestamp: float,
    frame_numbers: list[int],
    frame_times: list[float],
    predictions_by_frame: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        prediction
        for prediction in _faces_near_timestamp(
            timestamp,
            frame_numbers,
            frame_times,
            predictions_by_frame,
        )
        if _is_speaking_prediction(prediction)
    ]


def _tile_layout_signature(
    tiles: list[dict],
    frame_shape: tuple[int, ...],
) -> tuple[Any, ...]:
    height, width = frame_shape[:2]
    return (
        width,
        height,
        *tuple(
            tuple(
                round(tile[key] / LAYOUT_TOLERANCE_PIXELS)
                for key in ("x1", "y1", "x2", "y2")
            )
            for tile in tiles
        ),
    )


def _tile_grid_positions(tiles: list[dict]) -> dict[int, tuple[int, int]]:
    if not tiles:
        return {}

    heights = [
        max(1, tile["y2"] - tile["y1"])
        for tile in tiles
    ]
    row_tolerance = max(8.0, float(sorted(heights)[len(heights) // 2]) * 0.35)
    rows: list[list[int]] = []
    row_centers: list[float] = []
    for tile_index in sorted(
        range(len(tiles)),
        key=lambda index: (
            (tiles[index]["y1"] + tiles[index]["y2"]) / 2,
            tiles[index]["x1"],
        ),
    ):
        center_y = (tiles[tile_index]["y1"] + tiles[tile_index]["y2"]) / 2
        row_index = next(
            (
                index
                for index, center in enumerate(row_centers)
                if abs(center_y - center) <= row_tolerance
            ),
            None,
        )
        if row_index is None:
            rows.append([tile_index])
            row_centers.append(float(center_y))
        else:
            rows[row_index].append(tile_index)
            row_centers[row_index] = sum(
                (tiles[index]["y1"] + tiles[index]["y2"]) / 2
                for index in rows[row_index]
            ) / len(rows[row_index])

    ordered_rows = sorted(range(len(rows)), key=lambda index: row_centers[index])
    positions = {}
    for row_number, row_index in enumerate(ordered_rows):
        for column_number, tile_index in enumerate(
            sorted(rows[row_index], key=lambda index: tiles[index]["x1"])
        ):
            positions[tile_index] = (row_number, column_number)
    return positions


def select_layout_snapshot(
    snapshots: list[dict[str, Any]],
    window_index: int,
    timestamp: float,
) -> dict[str, Any] | None:
    candidates = [
        snapshot
        for snapshot in snapshots
        if snapshot["window_index"] == window_index
    ]
    if not candidates:
        return None
    prior = [
        snapshot
        for snapshot in candidates
        if snapshot["timestamp"] <= timestamp
    ]
    if prior:
        return max(prior, key=lambda snapshot: snapshot["timestamp"])
    return min(
        candidates,
        key=lambda snapshot: abs(snapshot["timestamp"] - timestamp),
    )


def _reusable_snapshot_tile_label(
    snapshot: dict[str, Any] | None,
    window_index: int,
    timestamp: float,
    tile_index: int,
    tile: dict[str, Any],
    tile_labels: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if snapshot is None or snapshot.get("window_index") != window_index:
        return None

    snapshot_timestamp = snapshot.get("timestamp")
    if (
        not isinstance(snapshot_timestamp, (int, float))
        or snapshot_timestamp > timestamp
        or timestamp - snapshot_timestamp > 1.0 / LAYOUT_SAMPLE_FPS + 1e-6
    ):
        return None

    snapshot_tiles = snapshot.get("tiles")
    label_offset = snapshot.get("label_offset")
    if (
        not isinstance(snapshot_tiles, list)
        or not isinstance(label_offset, int)
        or tile_index >= len(snapshot_tiles)
        or label_offset + tile_index >= len(tile_labels)
    ):
        return None

    snapshot_tile = snapshot_tiles[tile_index]
    if any(
        snapshot_tile.get(key) != tile.get(key)
        for key in ("x1", "y1", "x2", "y2")
    ):
        return None

    label = tile_labels[label_offset + tile_index]
    name = label.get("speaker_name")
    if (
        label.get("tile_index") != tile_index
        or not isinstance(name, str)
        or not name.strip()
    ):
        return None
    return label


def _window_index_for_timestamp(
    windows: list[dict[str, float]],
    timestamp: float,
) -> int | None:
    for index, window in enumerate(windows):
        if window["start_seconds"] <= timestamp <= window["end_seconds"]:
            return index
    if not windows:
        return None
    return min(
        range(len(windows)),
        key=lambda index: min(
            abs(timestamp - windows[index]["start_seconds"]),
            abs(timestamp - windows[index]["end_seconds"]),
        ),
    )


def nearest_active_face(
    track_id: str,
    start: float,
    end: float,
    active_by_track: dict[str, list[dict[str, Any]]],
    times_by_track: dict[str, list[float]],
) -> dict[str, Any] | None:
    track_predictions = active_by_track.get(track_id, [])
    track_times = times_by_track.get(track_id, [])
    left = bisect_left(track_times, max(0.0, start - 0.1))
    right = bisect_right(track_times, end + 0.1)
    if left >= right:
        return None

    midpoint = (max(0.0, start) + end) / 2
    return min(
        track_predictions[left:right],
        key=lambda prediction: abs(
            float(prediction["timestamp_seconds"]) - midpoint
        ),
    )




def _normalized_name(name: str) -> str:
    return "".join(character for character in name.casefold() if character.isalnum())


def _is_truncated_name(name: str) -> bool:
    return name.rstrip().endswith(("...", "…", "..", "-"))


def assign_intervals(
    segments: list[dict[str, Any]],
    segment_tiles: dict[int, int],
    tile_labels: list[dict[str, Any]],
    ambiguous_segments: set[int],
    end_seconds: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    identified: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    complete_names = {
        label["speaker_name"].strip()
        for label in tile_labels
        if isinstance(label.get("speaker_name"), str)
        and label["speaker_name"].strip()
        and not _is_truncated_name(label["speaker_name"])
    }

    def resolved_tile_name(label: dict[str, Any] | None) -> str | None:
        if label is None:
            return None
        name = label.get("speaker_name")
        if not isinstance(name, str) or not name.strip():
            return None
        name = name.strip()
        if not _is_truncated_name(name):
            return name
        prefix = _normalized_name(name)
        if len(prefix) < 7:
            return None
        matches = {
            candidate
            for candidate in complete_names
            if len(_normalized_name(candidate)) > len(prefix)
            and _normalized_name(candidate).startswith(prefix)
        }
        return next(iter(matches)) if len(matches) == 1 else None

    for index, segment in enumerate(segments):
        start = max(0.0, float(segment["start_seconds"]))
        end = min(end_seconds, float(segment["end_seconds"]))
        if end <= start:
            continue

        track_id = segment["track_id"]
        tile_label_index = segment_tiles.get(index)
        tile_label = (
            tile_labels[tile_label_index]
            if tile_label_index is not None
            else None
        )
        speaker_name = resolved_tile_name(tile_label)
        if (
            index in ambiguous_segments
            or tile_label is None
            or speaker_name is None
        ):
            unresolved.append({
                "track_id": track_id,
                "start": round(start, 3),
                "end": round(end, 3),
                "start_time": format_timestamp(start),
                "end_time": format_timestamp(end),
                "reason": (
                    "No confident name-to-tile match was available for this interval."
                ),
            })
            continue

        identified_item = {
            "speaker_name": speaker_name,
            "track_id": track_id,
            "start": round(start, 3),
            "end": round(end, 3),
            "start_time": format_timestamp(start),
            "end_time": format_timestamp(end),
            "identity_confidence": round(tile_label["ocr_confidence"], 3),
            "tile_label_index": tile_label_index,
            "tile_index": tile_label.get("tile_index"),
            "tile_box": tile_label.get("tile_box"),
            "tile_observed_at_seconds": tile_label.get("timestamp_seconds"),
        }
        if (
            isinstance(segment.get("mean_raw_score"), (int, float))
            and isinstance(segment.get("max_raw_score"), (int, float))
            and segment.get("raw_score_available") is True
        ):
            identified_item["mean_raw_score"] = round(
                float(segment["mean_raw_score"]),
                3,
            )
            identified_item["max_raw_score"] = round(
                float(segment["max_raw_score"]),
                3,
            )
            identified_item["raw_score_available"] = True
            if segment.get("raw_score_competing") is True:
                identified_item["raw_score_competing"] = True
            if isinstance(segment.get("raw_score_semantics"), str):
                identified_item["raw_score_semantics"] = segment[
                    "raw_score_semantics"
                ]
        identified.append(identified_item)

    return identified, unresolved


def generate(
    end_seconds: float,
    video_path: Path = VIDEO_PATH,
    predictions_path: Path = PREDICTIONS_PATH,
    timestamps_path: Path = TIMESTAMPS_PATH,
    output_path: Path = OUTPUT_PATH,
    ocr_engine: str = "paddle",
    easyocr_min_confidence: float | None = None,
) -> dict[str, Any]:
    if end_seconds <= 0:
        raise ValueError("Duration must be greater than zero.")
    if ocr_engine not in {"paddle", "easyocr"}:
        raise ValueError(f"Unsupported OCR engine: {ocr_engine}")
    if easyocr_min_confidence is not None and not (
        0.0 <= easyocr_min_confidence <= 1.0
    ):
        raise ValueError("EasyOCR minimum confidence must be between 0 and 1.")
    if ocr_engine == "paddle" and easyocr_min_confidence is not None:
        raise ValueError(
            "easyocr_min_confidence can only be used with the EasyOCR engine."
        )
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if not predictions_path.is_file() or not timestamps_path.is_file():
        raise FileNotFoundError("Required TalkNet predictions or timestamps are missing.")

    if str(EXPERIMENT_ROOT) not in sys.path:
        sys.path.insert(0, str(EXPERIMENT_ROOT))
    import identify_speaker_names as mapping

    started = time.perf_counter()
    prediction_data = mapping.load_json(predictions_path)
    timestamp_data = mapping.load_json(timestamps_path)
    prediction_video = prediction_data.get("video")
    if (
        not isinstance(prediction_video, str)
        or Path(prediction_video).resolve() != video_path.resolve()
    ):
        raise ValueError(
            "TalkNet predictions were not generated from the requested video."
        )
    predictions = [
        prediction
        for prediction in mapping.normalize_predictions(prediction_data)
        if (
            mapping.get_prediction_time(prediction) is not None
            and mapping.get_face_box(prediction) is not None
            and mapping.get_track_id(prediction) is not None
        )
    ]
    segments = mapping.normalize_segments(timestamp_data)
    fps = float(prediction_data["source_fps"])
    available_end = min(float(prediction_data.get("end_seconds", end_seconds)), end_seconds)
    if available_end <= 0 or fps <= 0:
        raise ValueError("TalkNet metadata has an invalid time range or frame rate.")

    source_windows = prediction_data.get("speech_windows")
    if not isinstance(source_windows, list):
        raise ValueError("TalkNet predictions must include speech_windows.")
    windows = []
    for source_window in source_windows:
        start = max(0.0, float(source_window["start_seconds"]))
        end = min(available_end, float(source_window["end_seconds"]))
        if end > start:
            windows.append({
                "start_seconds": start,
                "end_seconds": end,
            })

    predictions_by_frame: dict[int, list[dict[str, Any]]] = {}
    for prediction in predictions:
        frame_number = prediction.get("frame_number")
        if frame_number is not None:
            predictions_by_frame.setdefault(int(frame_number), []).append(prediction)
    frame_numbers = sorted(predictions_by_frame)
    frame_times = [
        float(predictions_by_frame[frame_number][0]["timestamp_seconds"])
        for frame_number in frame_numbers
    ]

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    try:
        video_fps = capture.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0 or abs(video_fps - fps) > 0.01:
            raise RuntimeError(
                f"Video FPS ({video_fps}) does not match TalkNet FPS ({fps})."
            )
        tile_labels: list[dict[str, Any]] = []
        layout_snapshots: list[dict[str, Any]] = []
        layout_reference_times: list[float] = []
        track_tile_observations: list[dict[str, Any]] = []
        ocr = None
        ocr_calls = 0
        ocr_cache_hits = 0
        ocr_cache: dict[
            tuple[tuple[int, ...], str, bytes],
            tuple[str, float] | None,
        ] = {}
        layout_label_reuses = 0
        sample_step = 1.0 / LAYOUT_SAMPLE_FPS
        windows_to_sample = windows if segments else []
        for window_index, window in enumerate(windows_to_sample):
            timestamp = window["start_seconds"]
            previous_signature = None
            previous_small_frame = None
            current_label_offset = None
            last_ocr_timestamp = None
            first_sample = True
            while timestamp < window["end_seconds"] - 1e-9:
                frame = read_frame_at(capture, timestamp)
                tiles = _ordered_tiles(mapping.detect_tiles(frame))
                if _is_large_single_tile_layout(tiles, frame.shape):
                    reference_faces = _faces_near_timestamp(
                        timestamp,
                        frame_numbers,
                        frame_times,
                        predictions_by_frame,
                    )
                    gallery_tiles = _face_inferred_gallery_tiles(
                        frame,
                        reference_faces,
                    )
                    if gallery_tiles is not None:
                        tiles = _ordered_tiles(gallery_tiles)
                    else:
                        tiles = _speaker_tiles_for_layout(
                            tiles,
                            frame.shape,
                            [
                                face
                                for face in reference_faces
                                if _is_speaking_prediction(face)
                            ],
                        )
                signature = _tile_layout_signature(tiles, frame.shape)
                small_frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                    (32, 18),
                    interpolation=cv2.INTER_AREA,
                )
                frame_change = (
                    0.0
                    if previous_small_frame is None
                    else float(cv2.absdiff(previous_small_frame, small_frame).mean())
                )
                layout_changed = signature != previous_signature
                significant_frame_change = (
                    frame_change >= LARGE_FRAME_CHANGE_THRESHOLD
                    and (
                        last_ocr_timestamp is None
                        or timestamp - last_ocr_timestamp >= 1.0
                    )
                )
                reread_names = bool(tiles) and (
                    first_sample or layout_changed or significant_frame_change
                )
                if reread_names:
                    if ocr is None:
                        ocr = mapping.initialize_ocr(ocr_engine)
                    current_label_offset = len(tile_labels)
                    positions = _tile_grid_positions(tiles)
                    for tile_index, tile in enumerate(tiles):
                        crop = mapping.crop_participant_label(frame, tile)
                        if crop is None:
                            result = None
                        else:
                            result, cache_hit = _cached_ocr_result(
                                crop,
                                ocr_cache,
                                lambda candidate: mapping.ocr_one_tile(
                                    ocr,
                                    candidate,
                                    engine=ocr_engine,
                                ),
                            )
                            if cache_hit:
                                ocr_cache_hits += 1
                            else:
                                ocr_calls += 1
                        candidate_name, score = (
                            result if result is not None else (None, 0.0)
                        )
                        name = _confirmed_ocr_name(
                            candidate_name,
                            score,
                            ocr_engine,
                            easyocr_min_confidence,
                        )
                        row, column = positions[tile_index]
                        label = {
                            "tile_index": tile_index,
                            "row": row,
                            "column": column,
                            "timestamp_seconds": round(timestamp, 3),
                            "tile_box": {
                                key: int(tile[key])
                                for key in ("x1", "y1", "x2", "y2")
                            },
                            "speaker_name": name,
                            "ocr_confidence": round(float(score), 4),
                        }
                        if ocr_engine == "easyocr":
                            label["ocr_candidate_name"] = candidate_name
                        tile_labels.append(label)
                    layout_reference_times.append(timestamp)
                    last_ocr_timestamp = timestamp
                elif not tiles:
                    current_label_offset = None

                layout_snapshots.append({
                    "window_index": window_index,
                    "timestamp": timestamp,
                    "tiles": tiles,
                    "layout_signature": signature,
                    "label_offset": current_label_offset,
                })
                previous_signature = signature
                previous_small_frame = small_frame
                first_sample = False
                timestamp += sample_step

        decoded_frame_number = -1
        frame_mapping_started = time.perf_counter()
        processed_frame_count = 0
        if frame_numbers:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for frame_number in frame_numbers:
            processed_frame_count += 1
            if processed_frame_count % 1000 == 0:
                print(
                    "Frame mapping progress: "
                    f"{processed_frame_count}/{len(frame_numbers)}; "
                    f"OCR calls {ocr_calls}; "
                    f"sampled labels reused {layout_label_reuses}; "
                    f"elapsed {time.perf_counter() - frame_mapping_started:.1f}s"
                )
            frame_faces = predictions_by_frame[frame_number]
            positive_faces = [
                face
                for face in frame_faces
                if face.get("speaking") is True
                or (
                    isinstance(face.get("raw_score"), (int, float))
                    and not isinstance(face.get("raw_score"), bool)
                    and float(face["raw_score"]) >= 0
                )
            ]
            if not positive_faces:
                continue

            timestamp = float(frame_faces[0]["timestamp_seconds"])
            if not any(
                window["start_seconds"] <= timestamp < window["end_seconds"]
                for window in windows
            ):
                continue
            window_index = _window_index_for_timestamp(windows, timestamp)
            frame, decoded_frame_number = read_frame_at_index(
                capture,
                frame_number,
                decoded_frame_number,
            )

            tiles = _ordered_tiles(mapping.detect_tiles(frame))
            if _is_large_single_tile_layout(tiles, frame.shape):
                gallery_tiles = _face_inferred_gallery_tiles(
                    frame,
                    frame_faces,
                )
                if gallery_tiles is not None:
                    tiles = _ordered_tiles(gallery_tiles)
                else:
                    tiles = _speaker_tiles_for_layout(
                        tiles,
                        frame.shape,
                        positive_faces,
                    )
            snapshot = (
                select_layout_snapshot(
                    layout_snapshots,
                    window_index,
                    timestamp,
                )
                if window_index is not None
                else None
            )
            tile_ocr: dict[int, tuple[str | None, float, str | None]] = {}
            for face in positive_faces:
                track_id = mapping.get_track_id(face)
                raw_score = face.get("raw_score")
                face_box = mapping.get_face_box(face)
                observation: dict[str, Any] = {
                    "frame_number": frame_number,
                    "timestamp_seconds": round(timestamp, 3),
                    "track_id": track_id,
                    "raw_score": (
                        float(raw_score)
                        if isinstance(raw_score, (int, float))
                        and not isinstance(raw_score, bool)
                        else None
                    ),
                    "speaking": face.get("speaking"),
                    "face_box": (
                        {
                            "x1": face_box[0],
                            "y1": face_box[1],
                            "x2": face_box[2],
                            "y2": face_box[3],
                        }
                        if face_box is not None
                        else None
                    ),
                    "speaker_name": None,
                    "tile_index": None,
                    "tile_box": None,
                    "ocr_confidence": None,
                    "mapping_status": "missing_track_or_face_box",
                }
                if track_id is None or face_box is None:
                    track_tile_observations.append(observation)
                    continue

                center_x = (face_box[0] + face_box[2]) / 2
                center_y = (face_box[1] + face_box[3]) / 2
                containing_tiles = [
                    (tile_index, tile)
                    for tile_index, tile in enumerate(tiles)
                    if (
                        tile["x1"] <= center_x <= tile["x2"]
                        and tile["y1"] <= center_y <= tile["y2"]
                    )
                ]
                if len(containing_tiles) != 1:
                    observation["mapping_status"] = (
                        "ambiguous_tile_match"
                        if containing_tiles
                        else "no_tile_match"
                    )
                    track_tile_observations.append(observation)
                    continue

                tile_index, tile = containing_tiles[0]
                occupants = {
                    str(mapping.get_track_id(other_face))
                    for other_face in frame_faces
                    if (
                        mapping.get_track_id(other_face) is not None
                        and (other_box := mapping.get_face_box(other_face))
                        is not None
                        and mapping.find_tile_for_face(other_box, [tile]) == tile
                    )
                }
                if len(occupants) > 1:
                    observation["mapping_status"] = "multiple_tracks_in_tile"
                    track_tile_observations.append(observation)
                    continue

                observed_at = timestamp
                if tile_index not in tile_ocr:
                    sampled_label = _reusable_snapshot_tile_label(
                        snapshot,
                        window_index,
                        timestamp,
                        tile_index,
                        tile,
                        tile_labels,
                    ) if window_index is not None else None
                    if sampled_label is not None:
                        name = sampled_label["speaker_name"].strip()
                        score = float(sampled_label["ocr_confidence"])
                        candidate_name = sampled_label.get(
                            "ocr_candidate_name",
                            name,
                        )
                        observed_at = float(
                            sampled_label["timestamp_seconds"]
                        )
                        layout_label_reuses += 1
                    else:
                        if ocr is None:
                            ocr = mapping.initialize_ocr(ocr_engine)
                        crop = mapping.crop_participant_label(frame, tile)
                        if crop is None:
                            result = None
                        else:
                            result, cache_hit = _cached_ocr_result(
                                crop,
                                ocr_cache,
                                lambda candidate: mapping.ocr_one_tile(
                                    ocr,
                                    candidate,
                                    engine=ocr_engine,
                                ),
                            )
                            if cache_hit:
                                ocr_cache_hits += 1
                            else:
                                ocr_calls += 1
                        candidate_name, score = (
                            result if result is not None else (None, 0.0)
                        )
                        name = _confirmed_ocr_name(
                            candidate_name,
                            score,
                            ocr_engine,
                            easyocr_min_confidence,
                        )
                    tile_ocr[tile_index] = (
                        name.strip() if isinstance(name, str) and name.strip() else None,
                        float(score),
                        candidate_name,
                    )
                name, score, candidate_name = tile_ocr[tile_index]
                observation.update({
                    "speaker_name": name,
                    "tile_index": tile_index,
                    "tile_observed_at_seconds": round(observed_at, 3),
                    "tile_box": {
                        key: int(tile[key])
                        for key in ("x1", "y1", "x2", "y2")
                    },
                    "ocr_confidence": round(score, 4),
                    "mapping_status": (
                        "mapped" if name is not None else "unresolved_tile_name"
                    ),
                })
                if ocr_engine == "easyocr":
                    observation["ocr_candidate_name"] = candidate_name
                track_tile_observations.append(observation)
    finally:
        capture.release()

    active_by_track: dict[str, list[dict[str, Any]]] = {}
    for prediction in predictions:
        frame_number = prediction.get("frame_number")
        if prediction.get("speaking") is True:
            track_id = mapping.get_track_id(prediction)
            if track_id is not None:
                active_by_track.setdefault(track_id, []).append(prediction)
    times_by_track = {
        track_id: [float(item["timestamp_seconds"]) for item in track_predictions]
        for track_id, track_predictions in active_by_track.items()
    }

    segment_tiles: dict[int, int] = {}
    ambiguous_segments: set[int] = set()
    for index, segment in enumerate(segments):
        start = mapping.segment_start(segment)
        end = mapping.segment_end(segment)
        track_id = mapping.segment_track_id(segment)
        if (
            start is None
            or end is None
            or end <= start
            or start >= available_end
            or end <= 0
            or track_id is None
        ):
            continue

        clipped_start = max(0.0, start)
        clipped_end = min(available_end, end)
        active_prediction = nearest_active_face(
            track_id,
            clipped_start,
            clipped_end,
            active_by_track,
            times_by_track,
        )
        if active_prediction is None:
            continue

        active_timestamp = float(active_prediction["timestamp_seconds"])
        frame_number = active_prediction.get("frame_number")
        frame_faces = (
            predictions_by_frame.get(int(frame_number), [])
            if frame_number is not None
            else []
        )
        positive_faces = [
            face
            for face in frame_faces
            if face.get("speaking") is True
            or (
                isinstance(face.get("raw_score"), (int, float))
                and float(face["raw_score"]) >= 0
            )
        ]
        positive_tracks = {
            str(mapping.get_track_id(face))
            for face in positive_faces
            if mapping.get_track_id(face) is not None
        }
        positive_scores = [
            float(face["raw_score"])
            for face in positive_faces
            if isinstance(face.get("raw_score"), (int, float))
        ]
        top_positive_score = max(positive_scores, default=None)
        segment_track_score = (
            float(active_prediction["raw_score"])
            if isinstance(active_prediction.get("raw_score"), (int, float))
            else None
        )
        segment["raw_score_competing"] = bool(
            len(positive_tracks) > 1
            or (
                top_positive_score is not None
                and segment_track_score is not None
                and top_positive_score > segment_track_score
            )
            or (
                top_positive_score is not None
                and segment_track_score is not None
                and top_positive_score == segment_track_score
                and len(positive_tracks) > 1
            )
        )
        window_index = _window_index_for_timestamp(windows, active_timestamp)
        if window_index is None:
            continue
        snapshot = select_layout_snapshot(
            layout_snapshots,
            window_index,
            active_timestamp,
        )
        if snapshot is None or snapshot["label_offset"] is None:
            continue
        face_box = mapping.get_face_box(active_prediction)
        if face_box is None:
            continue
        tile = mapping.find_tile_for_face(face_box, snapshot["tiles"])
        if tile is None:
            continue
        tile_index = snapshot["tiles"].index(tile)

        frame_number = active_prediction.get("frame_number")
        frame_faces = predictions_by_frame.get(int(frame_number), [])
        occupants = set()
        for face in frame_faces:
            face_box = mapping.get_face_box(face)
            if (
                face_box is not None
                and mapping.find_tile_for_face(
                    face_box,
                    snapshot["tiles"],
                ) == tile
            ):
                occupants.add(mapping.get_track_id(face))
        occupants.discard(None)
        if len(occupants) > 1:
            ambiguous_segments.add(index)
        else:
            segment_tiles[index] = snapshot["label_offset"] + tile_index

    identified, unresolved = assign_intervals(
        segments,
        segment_tiles,
        tile_labels,
        ambiguous_segments,
        available_end,
    )
    identified.sort(key=lambda item: (item["start"], item["end"], str(item["track_id"])))
    unresolved.sort(key=lambda item: (item["start"], item["end"], str(item["track_id"])))

    result = {
        "video": str(video_path),
        "prediction_file": str(predictions_path),
        "timestamp_file": str(timestamps_path),
        "processed_until_seconds": round(available_end, 3),
        "ocr_engine": (
            "PaddleOCR" if ocr_engine == "paddle" else "EasyOCR (CUDA)"
        ),
        "ocr_min_confidence": (
            MIN_SINGLE_FRAME_OCR_CONFIDENCE
            if ocr_engine == "paddle"
            else easyocr_min_confidence
        ),
        "layout_validation_seconds": [
            round(timestamp, 3)
            for timestamp in layout_reference_times
        ],
        "tile_labels": tile_labels,
        "track_tile_observations": track_tile_observations,
        "speaker_intervals": identified,
        "unresolved_intervals": unresolved,
        "processing_stats": {
            "source_segments": len(segments),
            "identified_intervals": len(identified),
            "unresolved_intervals": len(unresolved),
            "ocr_calls": ocr_calls,
            "ocr_cache_hits": ocr_cache_hits,
            "layout_label_reuses": layout_label_reuses,
            "reference_frames": len(layout_reference_times),
            "layout_samples": len(layout_snapshots),
            "track_tile_observations": len(track_tile_observations),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "limitations": [
            "Legacy interval tile labels are sampled at 2 FPS; frame-level track-to-tile mappings are recorded at TalkNet prediction timestamps.",
            "Layout or participant changes between TalkNet prediction frames may be missed.",
            "Timestamped face-to-tile OCR observations are emitted only for TalkNet prediction frames; no layout is assumed between those frames.",
            "Unclear tile labels and ambiguous face-to-tile matches remain unresolved.",
            "OCR confidence is a recognizer score, not a calibrated identity probability.",
        ],
    }
    if ocr_engine == "easyocr" and easyocr_min_confidence is None:
        result["limitations"].append(
            "EasyOCR names are diagnostic candidates only until an explicitly "
            "validated --easyocr-min-confidence is supplied."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map TalkNet face tracks to Zoho participant tile labels."
    )
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--video", type=Path, default=VIDEO_PATH)
    parser.add_argument("--predictions-json", type=Path, default=PREDICTIONS_PATH)
    parser.add_argument("--timestamps-json", type=Path, default=TIMESTAMPS_PATH)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--ocr-engine",
        choices=("paddle", "easyocr"),
        default="paddle",
        help="OCR backend; PaddleOCR on CPU remains the default.",
    )
    parser.add_argument(
        "--easyocr-min-confidence",
        type=float,
        help=(
            "Explicit EasyOCR score cutoff required to confirm names. Without "
            "it, EasyOCR names are recorded as candidates and intervals stay unresolved."
        ),
    )
    args = parser.parse_args()
    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be greater than zero.")
    if args.ocr_engine == "paddle" and args.easyocr_min_confidence is not None:
        parser.error("--easyocr-min-confidence requires --ocr-engine easyocr.")
    result = generate(
        args.duration_seconds,
        video_path=args.video,
        predictions_path=args.predictions_json,
        timestamps_path=args.timestamps_json,
        output_path=args.output_json,
        ocr_engine=args.ocr_engine,
        easyocr_min_confidence=args.easyocr_min_confidence,
    )
    stats = result["processing_stats"]
    print(
        f"Named intervals: {stats['identified_intervals']}; "
        f"unresolved: {stats['unresolved_intervals']}; "
        f"OCR calls: {stats['ocr_calls']}; "
        f"elapsed: {stats['elapsed_seconds']:.2f}s"
    )
    print(f"JSON: {args.output_json}")


if __name__ == "__main__":
    main()
