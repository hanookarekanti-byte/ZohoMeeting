import argparse
import csv
import io
import json
import re
import shutil
import subprocess
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


EXPERIMENT_ROOT = Path(r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test")
VIDEO_PATH = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings"
    r"\webcamevideoFolder\webcameonVideo.mp4"
)
PREDICTIONS_PATH = (
    EXPERIMENT_ROOT / "output" / "predictions" / "talknet_predictions_0_600s.json"
)
TIMESTAMPS_PATH = (
    EXPERIMENT_ROOT / "output" / "timestamps" / "speaker_timestamps_0_600s.json"
)
OUTPUT_JSON_PATH = (
    EXPERIMENT_ROOT / "output" / "timestamps" / "speaker_timestamps_named_0_600s.json"
)

SAMPLE_INTERVAL_SECONDS = 1.0
OCR_SCALE = 4
OCR_PSM = 11
OCR_MIN_CONFIDENCE = 0.40
MIN_IDENTITY_CONFIDENCE = 0.60
MIN_NAME_CHARACTERS = 3
MERGE_GAP_SECONDS = 0.75

Tile = tuple[int, int, int, int]
TileKey = tuple[int, int]
PIP_TILE_KEY: TileKey = (-1, -1)


def _dark_runs(values: np.ndarray, threshold: float = 18.0) -> list[tuple[int, int]]:
    dark_indices = np.flatnonzero(values < threshold)
    if not len(dark_indices):
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(dark_indices[0])
    for value in dark_indices[1:]:
        index = int(value)
        if index != previous + 1:
            runs.append((start, previous))
            start = index
        previous = index
    runs.append((start, previous))
    return runs


def _internal_dividers(gray: np.ndarray, axis: int) -> list[tuple[int, int]]:
    line_means = gray.mean(axis=axis)
    extent = len(line_means)
    maximum_width = max(8, round(extent * 0.015))
    return [
        (start, end)
        for start, end in _dark_runs(line_means)
        if 1 <= end - start + 1 <= maximum_width
        and extent * 0.05 <= start
        and end <= extent * 0.95
    ]


def _ranges_from_dividers(
    extent: int, dividers: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    for divider_start, divider_end in dividers:
        if divider_start > start:
            ranges.append((start, divider_start - 1))
        start = divider_end + 1
    if start < extent:
        ranges.append((start, extent - 1))
    return ranges


def detect_gallery_tiles(frame: np.ndarray) -> dict[TileKey, Tile] | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    column_dividers = _internal_dividers(gray, axis=0)
    row_dividers = _internal_dividers(gray, axis=1)
    columns = _ranges_from_dividers(frame.shape[1], column_dividers)
    rows = _ranges_from_dividers(frame.shape[0], row_dividers)
    if not column_dividers or not row_dividers or len(columns) > 8 or len(rows) > 8:
        return None

    visible_columns = np.flatnonzero(gray.mean(axis=0) > 5)
    visible_rows = np.flatnonzero(gray.mean(axis=1) > 5)
    if len(visible_columns):
        if columns[0][0] == 0:
            columns[0] = (int(visible_columns[0]), columns[0][1])
        if columns[-1][1] == frame.shape[1] - 1:
            columns[-1] = (columns[-1][0], int(visible_columns[-1]))
    if len(visible_rows):
        if rows[0][0] == 0:
            rows[0] = (int(visible_rows[0]), rows[0][1])
        if rows[-1][1] == frame.shape[0] - 1:
            rows[-1] = (rows[-1][0], int(visible_rows[-1]))

    tiles: dict[TileKey, Tile] = {}
    for row_index, (top, bottom) in enumerate(rows):
        for column_index, (left, right) in enumerate(columns):
            if right - left >= 80 and bottom - top >= 60:
                tiles[(row_index, column_index)] = (left, top, right, bottom)
    return tiles or None


def detect_picture_in_picture_tile(
    frame: np.ndarray, faces: list[dict[str, Any]]
) -> dict[TileKey, Tile] | None:
    if len(faces) != 1:
        return None
    height, width = frame.shape[:2]
    face = faces[0]
    x1, y1, x2, y2 = (float(face[k]) for k in ("x1", "y1", "x2", "y2"))
    face_width, face_height = x2 - x1, y2 - y1
    if face_width <= 0 or face_height <= 0:
        return None
    if (
        x1 < width * 0.75 or x2 < width * 0.9
        or y1 > height * 0.12 or y2 > height * 0.2
        or face_width > width * 0.15 or face_height > height * 0.2
    ):
        return None
    tile = (
        max(0, round(x1 - face_width * 1.5)),
        max(0, round(y1 - face_height * 0.5)),
        width - 1,
        min(height - 1, round(y2 + face_height * 0.25)),
    )
    return {PIP_TILE_KEY: tile}


def locate_tile(x: float, y: float, tiles: dict[TileKey, Tile]) -> TileKey | None:
    for key, (left, top, right, bottom) in tiles.items():
        if left <= x <= right and top <= y <= bottom:
            return key
    return None


def _resolve_tesseract() -> str:
    executable = shutil.which("tesseract")
    if executable:
        return executable
    fallback = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(
        "Tesseract was not found. Install it or add tesseract.exe to PATH."
    )


def _clean_token(token: str) -> str:
    token = token.strip()
    token = re.sub(r"^[^A-Za-z'-]+|[^A-Za-z'-]+$", "", token)
    return token.replace("|", "I").strip("'-")


def _ocr_one_tile(
    frame: np.ndarray,
    tile: Tile,
    tesseract_path: str,
) -> tuple[str, float] | None:
    left, top, right, bottom = tile
    tile_height = bottom - top + 1
    label_height = max(28, round(tile_height * 0.22))
    label_top = max(top, bottom - label_height + 1)
    crop = frame[label_top:bottom + 1, left:right + 1]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Keep the existing inverted, enlarged label preprocessing.
    processed = cv2.bitwise_not(gray)
    processed = cv2.resize(
        processed, None, fx=OCR_SCALE, fy=OCR_SCALE,
        interpolation=cv2.INTER_CUBIC,
    )
    image_buffer = io.BytesIO()
    Image.fromarray(processed).save(image_buffer, format="PNG")

    result = subprocess.run(
        [
            tesseract_path, "stdin", "stdout",
            "--psm", str(OCR_PSM), "tsv",
        ],
        input=image_buffer.getvalue(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        return None

    words: list[tuple[int, int, str, float]] = []
    lines = result.stdout.decode("utf-8", errors="replace").splitlines()
    for row in lines[1:]:
        columns = row.split("\t", 11)
        if len(columns) != 12 or columns[0] != "5":
            continue
        try:
            confidence = float(columns[10]) / 100.0
            left_pos = int(columns[6])
            top_pos = int(columns[7])
        except ValueError:
            continue
        token = _clean_token(columns[11])
        if (
            confidence >= OCR_MIN_CONFIDENCE
            and len(token) >= 2
            and re.search(r"[A-Za-z]", token)
        ):
            words.append((top_pos, left_pos, token, confidence))

    if not words:
        return None

    words.sort(key=lambda item: (item[0], item[1]))
    # Participant labels are short. Limit extraction to the first three
    # meaningful tokens so unrelated UI text is not treated as a name.
    tokens = words[:3]
    title_words = {"cr", "mayor", "dr", "mr", "mrs", "ms"}
    cleaned = [item[2] for item in tokens]
    if len(cleaned) >= 2 and cleaned[0].casefold() in {"may", "of"}:
        cleaned[0] = "Mayor"

    name = " ".join(word.title() for word in cleaned)
    name = re.sub(r"\s+", " ", name).strip()
    name_parts = [
        word for word in cleaned
        if word.casefold().strip(".") not in title_words
    ]
    if not name_parts:
        return None
    if sum(len(re.sub(r"[^A-Za-z]", "", word)) for word in name_parts) < MIN_NAME_CHARACTERS:
        return None

    confidence = sum(item[3] for item in tokens) / len(tokens)
    # A single OCR sample can be useful, but it should need stronger OCR.
    if len(name_parts) == 1 and confidence < 0.80:
        return None
    return name, confidence


def _is_speaking(face: dict[str, Any]) -> bool:
    value = face.get("speaking", False)
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes"}
    return bool(value)


def _name_similarity(left: str, right: str) -> float:
    left_norm = re.sub(r"[^a-z0-9]", "", left.casefold())
    right_norm = re.sub(r"[^a-z0-9]", "", right.casefold())
    if not left_norm or not right_norm:
        return 0.0
    return SequenceMatcher(None, left_norm, right_norm).ratio()


def _choose_name(observations: list[tuple[str, float]]) -> tuple[str | None, float]:
    if not observations:
        return None, 0.0

    # Cluster OCR variants by text similarity, then select the strongest
    # cluster. This is dynamic and does not contain any participant names.
    clusters: list[list[tuple[str, float]]] = []
    for candidate in observations:
        placed = False
        for cluster in clusters:
            if _name_similarity(candidate[0], cluster[0][0]) >= 0.76:
                cluster.append(candidate)
                placed = True
                break
        if not placed:
            clusters.append([candidate])

    best = max(
        clusters,
        key=lambda group: (
            sum(score for _, score in group),
            len(group),
            max(len(name) for name, _ in group),
        ),
    )
    representative = max(
        best,
        key=lambda item: (len(item[0].split()), len(item[0]), item[1]),
    )[0]
    average = sum(score for _, score in best) / len(best)
    repeat_bonus = min(0.10, max(0, len(best) - 1) * 0.04)
    confidence = min(0.99, average * 0.90 + repeat_bonus)
    if confidence < MIN_IDENTITY_CONFIDENCE:
        return None, confidence
    return representative, confidence


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _make_sample_frames(
    segments: list[dict[str, Any]],
    fps: float,
    effective_end: float,
    sample_interval: float,
) -> dict[int, list[int]]:
    """Map video frame numbers to the segment indexes that need OCR there."""
    frame_to_segments: dict[int, set[int]] = defaultdict(set)
    for index, segment in enumerate(segments):
        start = max(0.0, float(segment["start_seconds"]))
        end = min(effective_end, float(segment["end_seconds"]))
        if end < start:
            continue

        times = {start + 0.20, (start + end) / 2, max(start, end - 0.20)}
        current = start + sample_interval / 2
        while current < end:
            times.add(current)
            current += sample_interval

        for sample_time in times:
            if 0 <= sample_time <= effective_end:
                frame_number = round(sample_time * fps)
                frame_to_segments[frame_number].add(index)

    return {
        frame_number: sorted(indexes)
        for frame_number, indexes in frame_to_segments.items()
    }


def _merge_adjacent_same_name(
    intervals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge only consecutive same-name turns with a small gap."""
    merged: list[dict[str, Any]] = []
    for item in sorted(intervals, key=lambda row: (row["start"], row["end"])):
        if (
            merged
            and merged[-1]["speaker_name"].casefold() == item["speaker_name"].casefold()
            and item["start"] - merged[-1]["end"] <= MERGE_GAP_SECONDS
            and item["start"] >= merged[-1]["start"]
        ):
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
            merged[-1]["identity_confidence"] = round(
                (merged[-1]["identity_confidence"] + item["identity_confidence"]) / 2,
                3,
            )
            if item["track_id"] not in merged[-1]["track_ids"]:
                merged[-1]["track_ids"].append(item["track_id"])
        else:
            merged.append({
                "speaker_name": item["speaker_name"],
                "start": item["start"],
                "end": item["end"],
                "identity_confidence": item["identity_confidence"],
                "track_ids": [item["track_id"]],
            })
    return merged


def generate_named_timestamps(
    video_path: Path,
    predictions_path: Path,
    timestamps_path: Path,
    output_json_path: Path,
    sample_interval: float = SAMPLE_INTERVAL_SECONDS,
    end_seconds: float | None = None,
) -> dict[str, Any]:
    if sample_interval <= 0:
        raise ValueError("The OCR sample interval must be greater than zero.")
    try:
        output_json_path.resolve().relative_to(EXPERIMENT_ROOT.resolve())
    except ValueError as error:
        raise ValueError("Output must remain inside Zoho_ASD_Test.") from error

    prediction_data = _load_json(predictions_path)
    segments = _load_json(timestamps_path)
    if isinstance(segments, dict):
        segments = segments.get("segments", segments.get("speaker_intervals", []))
    if not isinstance(segments, list):
        raise ValueError("Timestamp JSON must contain a list of speaker segments.")

    fps = float(prediction_data["source_fps"])
    if fps <= 0:
        raise ValueError("Prediction JSON contains an invalid source_fps value.")
    predictions_by_frame = {
        int(item["frame_number"]): item
        for item in prediction_data.get("frames", [])
    }

    available_end = float(prediction_data.get("end_seconds", 0))
    if available_end <= 0:
        available_end = max(
            (int(frame) for frame in predictions_by_frame),
            default=0,
        ) / fps
    effective_end = available_end if end_seconds is None else min(available_end, end_seconds)
    if effective_end <= 0:
        raise ValueError("No usable prediction duration was found.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 or abs(video_fps - fps) > 0.01:
        cap.release()
        raise RuntimeError(
            f"Video FPS ({video_fps}) does not match prediction FPS ({fps})."
        )

    tesseract_path = _resolve_tesseract()
    frame_to_segments = _make_sample_frames(
        segments, fps, effective_end, sample_interval
    )
    observations_by_segment: dict[int, list[tuple[str, float]]] = defaultdict(list)
    ocr_calls = 0
    attempted_frames = 0
    frames_without_active_face = 0

    try:
        for frame_number in sorted(frame_to_segments):
            segment_indexes = frame_to_segments[frame_number]
            prediction = predictions_by_frame.get(frame_number)
            if prediction is None:
                continue

            # Only consider TalkNet faces explicitly marked as speaking.
            faces = [
                face for face in prediction.get("faces", [])
                if _is_speaking(face)
            ]
            if not faces:
                frames_without_active_face += 1
                continue

            relevant_track_ids = {
                int(segments[index]["track_id"]) for index in segment_indexes
            }
            active_faces = [
                face for face in faces
                if int(face.get("track_id", -999999)) in relevant_track_ids
            ]
            if not active_faces:
                frames_without_active_face += 1
                continue

            attempted_frames += 1
            frame_time = frame_number / fps
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            success, frame = cap.read()
            if not success:
                continue

            tiles = detect_gallery_tiles(frame)
            if tiles is None:
                tiles = detect_picture_in_picture_tile(frame, active_faces)
            if not tiles:
                continue

            # For each active track, OCR only the tile containing that face.
            for face in active_faces:
                center_x = (float(face["x1"]) + float(face["x2"])) / 2
                center_y = (float(face["y1"]) + float(face["y2"])) / 2
                tile_key = locate_tile(center_x, center_y, tiles)
                if tile_key is None:
                    continue

                tile = tiles[tile_key]
                result = _ocr_one_tile(frame, tile, tesseract_path)
                ocr_calls += 1
                if result is None:
                    continue

                track_id = int(face["track_id"])
                for segment_index in segment_indexes:
                    segment = segments[segment_index]
                    if int(segment["track_id"]) != track_id:
                        continue
                    start = float(segment["start_seconds"])
                    end = float(segment["end_seconds"])
                    # A sample must be inside this exact speaking interval.
                    if start - 0.05 <= frame_time <= end + 0.05:
                        observations_by_segment[segment_index].append(result)
    finally:
        cap.release()

    speaker_intervals: list[dict[str, Any]] = []
    unresolved_intervals: list[dict[str, Any]] = []

    for index, segment in enumerate(segments):
        start = float(segment["start_seconds"])
        end = float(segment["end_seconds"])
        if start > effective_end or end < 0:
            continue
        end = min(end, effective_end)
        track_id = int(segment["track_id"])
        name, confidence = _choose_name(observations_by_segment[index])

        interval = {
            "track_id": track_id,
            "start": round(max(0.0, start), 3),
            "end": round(end, 3),
        }
        if name is None:
            unresolved_intervals.append({
                **interval,
                "reason": "No sufficiently confident name was read from the active speaker tile.",
                "ocr_observations": len(observations_by_segment[index]),
                "identity_confidence": round(confidence, 3),
            })
        else:
            speaker_intervals.append({
                **interval,
                "speaker_name": name,
                "identity_confidence": round(confidence, 3),
            })

    # Merge consecutive intervals for the same displayed name, including
    # intervals whose internal TalkNet track IDs changed.
    merge_input = [
        {
            **item,
            "track_ids": [item["track_id"]],
        }
        for item in speaker_intervals
    ]
    merged_intervals = _merge_adjacent_same_name(merge_input)

    # Flat chronological output. Simultaneous speakers remain separate rows.
    merged_intervals.sort(key=lambda row: (row["start"], row["end"]))
    unresolved_intervals.sort(key=lambda row: (row["start"], row["end"]))

    output_data = {
        "video": str(video_path),
        "prediction_file": str(predictions_path),
        "timestamp_file": str(timestamps_path),
        "source_fps": fps,
        "processed_until_seconds": round(effective_end, 3),
        "speaker_intervals": merged_intervals,
        "unresolved_intervals": unresolved_intervals,
        "processing_stats": {
            "segments_in_source": len(segments),
            "identified_intervals": len(merged_intervals),
            "unresolved_intervals": len(unresolved_intervals),
            "sampled_frames_with_active_speakers": attempted_frames,
            "sampled_frames_without_matching_active_face": frames_without_active_face,
            "ocr_calls": ocr_calls,
        },
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2, ensure_ascii=False)

    output_csv_path = output_json_path.with_suffix(".csv")
    csv_rows = []
    for item in merged_intervals:
        csv_rows.append({
            "status": "identified",
            "speaker_name": item["speaker_name"],
            "track_ids": ",".join(map(str, item["track_ids"])),
            "start": item["start"],
            "end": item["end"],
            "identity_confidence": item["identity_confidence"],
            "reason": "",
        })
    for item in unresolved_intervals:
        csv_rows.append({
            "status": "unresolved",
            "speaker_name": "",
            "track_ids": str(item["track_id"]),
            "start": item["start"],
            "end": item["end"],
            "identity_confidence": item["identity_confidence"],
            "reason": item["reason"],
        })
    csv_rows.sort(key=lambda row: (row["start"], row["end"]))

    with output_csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        fields = [
            "status", "speaker_name", "track_ids", "start", "end",
            "identity_confidence", "reason",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Source segments: {len(segments)}")
    print(f"Identified intervals: {len(merged_intervals)}")
    print(f"Unresolved intervals: {len(unresolved_intervals)}")
    print(f"Sampled frames with active speakers: {attempted_frames}")
    print(f"Frames without matching active face: {frames_without_active_face}")
    print(f"Tesseract calls (active-speaker tiles only): {ocr_calls}")
    print(f"JSON: {output_json_path}")
    print(f"CSV: {output_csv_path}")
    return output_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read participant names only from the TalkNet-active speaker's "
            "Zoho meeting tile."
        )
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=SAMPLE_INTERVAL_SECONDS,
        help=f"Seconds between OCR retries inside each speaking interval (default: {SAMPLE_INTERVAL_SECONDS}).",
    )
    parser.add_argument(
        "--end-seconds",
        type=float,
        help="Optional shorter endpoint for a preview run.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=OUTPUT_JSON_PATH,
        help="Output JSON path; it must remain inside Zoho_ASD_Test.",
    )
    args = parser.parse_args()

    generate_named_timestamps(
        VIDEO_PATH,
        PREDICTIONS_PATH,
        TIMESTAMPS_PATH,
        args.output_json,
        sample_interval=args.sample_interval,
        end_seconds=args.end_seconds,
    )


if __name__ == "__main__":
    main()
