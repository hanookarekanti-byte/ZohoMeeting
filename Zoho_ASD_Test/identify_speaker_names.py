import math
import os
import re
import cv2
import csv
import json
import time
import argparse
import logging
import numpy as np
import torch

from pathlib import Path
from collections import defaultdict, Counter
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

from paddleocr import PaddleOCR


@dataclass
class FaceObservation:
    timestamp: float
    track_id: int
    name: str
    confidence: float
    score: float
    tile: tuple[int, int]


@dataclass
class FacePosition:
    timestamp: float
    track_id: int
    tile: tuple[int, int]


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = (
    BASE_DIR.parent
    / "data"
    / "recordings"
    / "webcamevideoFolder"
    / "webcameonVideo.mp4"
)

TALKNET_PREDICTIONS = (
    BASE_DIR
    / "output"
    / "predictions"
    / "talknet_predictions_0_600s.json"
)

TIMESTAMP_JSON = (
    BASE_DIR
    / "output"
    / "timestamps"
    / "speaker_timestamps_0_600s.json"
)

OUTPUT_JSON = (
    BASE_DIR
    / "output"
    / "timestamps"
    / "speaker_timestamps_named_0_600s.json"
)

OUTPUT_CSV = (
    BASE_DIR
    / "output"
    / "timestamps"
    / "speaker_timestamps_named_0_600s.csv"
)

DIAGNOSTIC_DIR = (
    BASE_DIR / "output" / "ocr_diagnostics"
)


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_SAMPLE_INTERVAL = 1.0

# Participant name usually appears in the bottom part of a tile.
LABEL_CROP_START = 0.64

# Minimum OCR confidence.
MIN_OCR_SCORE = 0.45

# Minimum repeated observations.
MIN_NAME_OBSERVATIONS = 2

# Similarity threshold for grouping OCR variations.
NAME_SIMILARITY_THRESHOLD = 0.80

# Minimum confidence for final name assignment.
MIN_FINAL_CONFIDENCE = 0.68

# Maximum diagnostic images to save.
MAX_DIAGNOSTIC_IMAGES = 40

# Print progress every N OCR calls.
PROGRESS_EVERY = 10


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("speaker_name_identifier")


# ============================================================
# JSON HELPERS
# ============================================================

def load_json(path: Path) -> Any:

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: Any):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# GENERAL HELPERS
# ============================================================

def get_value(data: Dict, keys: List[str], default=None):

    for key in keys:

        if key in data and data[key] is not None:
            return data[key]

    return default


def normalize_text(text: str) -> str:

    text = str(text).strip()

    if re.fullmatch(r"[A-Za-z][A-Za-z'-]*(?:\.[A-Za-z][A-Za-z'-]*)+", text):
        text = text.replace(".", " ").title()

    text = re.sub(
        r"[^A-Za-z0-9 .'-]",
        " ",
        text,
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_name(text: str) -> str:

    return normalize_text(text).lower()


# ============================================================
# PADDLEOCR INITIALIZATION
# ============================================================

def initialize_ocr(engine: str = "paddle"):
    if engine == "paddle":
        logger.info("Initializing PaddleOCR on CPU...")

        # Import torch before PaddleOCR to avoid the previously observed
        # Windows DLL loading issue.
        ocr = PaddleOCR(
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        logger.info("PaddleOCR initialized successfully.")
        return ocr

    if engine == "easyocr":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "EasyOCR GPU mode requires CUDA-enabled PyTorch and an available GPU."
            )
        try:
            import easyocr
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "EasyOCR is optional; install it in the TalkNet environment "
                "to use --ocr-engine easyocr."
            ) from exc

        logger.info("Initializing EasyOCR on CUDA...")
        ocr = easyocr.Reader(["en"], gpu=True, verbose=False)
        logger.info("EasyOCR initialized successfully on CUDA.")
        return ocr

    raise ValueError(f"Unsupported OCR engine: {engine}")


# ============================================================
# PADDLEOCR 3.x RESULT PARSER
# ============================================================

def result_to_text_scores(
    result: Any,
) -> List[Tuple[str, float]]:
    """
    Supports PaddleOCR 3.x predict() results.

    Example:
        [
            {
                "rec_texts": ["John Smith"],
                "rec_scores": [0.98]
            }
        ]
    """

    extracted = []

    if result is None:
        return extracted

    if isinstance(result, list):

        for item in result:

            extracted.extend(
                result_to_text_scores(item)
            )

        return extracted

    if hasattr(result, "json"):

        payload = result.json

        if callable(payload):
            payload = payload()

    elif isinstance(result, dict):

        payload = result

    else:

        return extracted

    if not isinstance(payload, dict):
        return extracted

    if isinstance(payload.get("res"), dict):

        payload = payload["res"]

    texts = (
        payload.get("rec_texts")
        or payload.get("texts")
        or []
    )

    scores = (
        payload.get("rec_scores")
        or payload.get("scores")
        or []
    )

    for index, text in enumerate(texts):

        score = 0.0

        if index < len(scores):

            try:
                score = float(scores[index])

            except (TypeError, ValueError):
                score = 0.0

        extracted.append(
            (str(text), score)
        )

    return extracted


def easyocr_result_to_text_scores(
    result: Any,
) -> List[Tuple[str, float]]:
    if not isinstance(result, list):
        return []

    recognized = []
    for item in result:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        text = item[1]
        if not isinstance(text, str):
            continue
        try:
            score = float(item[2])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue

        bounds = None
        points = item[0]
        if isinstance(points, (list, tuple)) and points:
            try:
                xs = [float(point[0]) for point in points]
                ys = [float(point[1]) for point in points]
                bounds = (min(xs), min(ys), max(xs), max(ys))
            except (IndexError, TypeError, ValueError):
                bounds = None
        recognized.append((bounds, text, score))

    recognized.sort(
        key=lambda item: (
            (item[0][1] + item[0][3]) / 2 if item[0] is not None else 0,
            item[0][0] if item[0] is not None else 0,
        )
    )
    lines: List[List[Tuple[Tuple[float, float, float, float] | None, str, float]]] = []
    for item in recognized:
        bounds = item[0]
        matching_lines = []
        if bounds is not None:
            for index, line in enumerate(lines):
                line_bounds = [entry[0] for entry in line if entry[0] is not None]
                if line_bounds and any(
                    bounds[1] < other[3] and bounds[3] > other[1]
                    for other in line_bounds
                ):
                    matching_lines.append(index)
        if len(matching_lines) == 1:
            lines[matching_lines[0]].append(item)
        else:
            lines.append([item])

    extracted = []
    for line in lines:
        line.sort(
            key=lambda item: item[0][0] if item[0] is not None else 0
        )
        extracted.append((
            " ".join(item[1].strip() for item in line if item[1].strip()),
            min(item[2] for item in line),
        ))
    return extracted


# ============================================================
# NAME VALIDATION
# ============================================================

INVALID_UI_WORDS = {
    "mute",
    "unmute",
    "audio",
    "video",
    "host",
    "participant",
    "participants",
    "meeting",
    "share",
    "screen",
    "chat",
    "recording",
    "record",
    "camera",
    "microphone",
    "speaker",
    "more",
    "raise",
    "hand",
    "leave",
    "end",
    "call",
}


def plausible_name(text: str) -> bool:

    text = normalize_text(text)

    if not text:
        return False

    if len(text) < 4 or len(text) > 60:
        return False

    words = text.split()

    # Require at least two words to reduce UI false positives.
    if len(words) < 2:
        return False

    if len(words) > 6:
        return False

    if any(
        word.lower() in INVALID_UI_WORDS
        for word in words
    ):
        return False

    if not any(
        any(char.isalpha() for char in word)
        for word in words
    ):
        return False

    return True


def extract_best_name(
    text_scores: List[Tuple[str, float]],
    min_score: float = MIN_OCR_SCORE,
) -> Optional[Tuple[str, float]]:

    candidates = []

    for text, score in text_scores:

        cleaned = normalize_text(text)

        if score < min_score:
            continue

        if not plausible_name(cleaned):
            continue

        candidates.append(
            (cleaned, score)
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return candidates[0]


# ============================================================
# VIDEO TILE DETECTION
# ============================================================

def detect_vertical_boundaries(
    frame: np.ndarray,
) -> List[int]:

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY,
    )

    column_means = np.mean(
        gray,
        axis=0,
    )

    boundaries = [0]

    threshold = min(
        35,
        np.percentile(column_means, 20),
    )

    in_dark_region = False
    start = 0

    for x, value in enumerate(column_means):

        if value < threshold:

            if not in_dark_region:

                start = x
                in_dark_region = True

        else:

            if in_dark_region:

                end = x

                if end - start >= 2:

                    center = (start + end) // 2

                    if 5 < center < width - 5:
                        boundaries.append(center)

                in_dark_region = False

    boundaries.append(width)

    return sorted(set(boundaries))


def detect_horizontal_boundaries(
    frame: np.ndarray,
) -> List[int]:

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY,
    )

    row_means = np.mean(
        gray,
        axis=1,
    )

    threshold = min(
        35,
        np.percentile(row_means, 20),
    )

    boundaries = [0]

    in_dark_region = False
    start = 0

    for y, value in enumerate(row_means):

        if value < threshold:

            if not in_dark_region:

                start = y
                in_dark_region = True

        else:

            if in_dark_region:

                end = y

                if end - start >= 2:

                    center = (start + end) // 2

                    if 5 < center < height - 5:
                        boundaries.append(center)

                in_dark_region = False

    boundaries.append(height)

    return sorted(set(boundaries))


def detect_tiles(
    frame: np.ndarray,
) -> List[Dict]:

    height, width = frame.shape[:2]

    x_boundaries = detect_vertical_boundaries(frame)

    y_boundaries = detect_horizontal_boundaries(frame)

    tiles = []

    for yi in range(len(y_boundaries) - 1):

        for xi in range(len(x_boundaries) - 1):

            x1 = x_boundaries[xi]
            x2 = x_boundaries[xi + 1]

            y1 = y_boundaries[yi]
            y2 = y_boundaries[yi + 1]

            tile_width = x2 - x1
            tile_height = y2 - y1

            if tile_width < width * 0.10:
                continue

            if tile_height < height * 0.10:
                continue

            if (
                tile_width * tile_height
                < width * height * 0.015
            ):
                continue

            tiles.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": tile_width,
                "height": tile_height,
            })

    return tiles


def detect_gallery_tiles(
    frame: np.ndarray,
) -> Optional[Dict[tuple[int, int], Tuple[int, int, int, int]]]:
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def dark_runs(values: np.ndarray) -> List[tuple[int, int]]:
        indexes = np.flatnonzero(values < 35)
        if not len(indexes):
            return []
        runs = []
        start = previous = int(indexes[0])
        for value in indexes[1:]:
            value = int(value)
            if value != previous + 1:
                runs.append((start, previous))
                start = value
            previous = value
        runs.append((start, previous))
        return runs

    column_runs = [
        run for run in dark_runs(gray.mean(axis=0))
        if run[1] - run[0] + 1 >= 2
    ]
    row_runs = [
        run for run in dark_runs(gray.mean(axis=1))
        if run[1] - run[0] + 1 >= 2
    ]

    def ranges(
        extent: int,
        dividers: List[tuple[int, int]],
    ) -> List[tuple[int, int]]:
        result = []
        start = 0
        for divider_start, divider_end in dividers:
            if divider_start > start:
                result.append((start, divider_start))
            start = divider_end + 1
        if start < extent:
            result.append((start, extent))
        return result

    x_ranges = ranges(width, column_runs)
    y_ranges = ranges(height, row_runs)
    if len(x_ranges) < 2 or len(y_ranges) < 2:
        return None
    tiles = {}
    for row, (y1, y2) in enumerate(y_ranges):
        for column, (x1, x2) in enumerate(x_ranges):
            if x2 - x1 >= width * 0.05 and y2 - y1 >= height * 0.05:
                tiles[(row, column)] = (x1, y1, x2 - 1, y2 - 1)
    return tiles or None


def detect_picture_in_picture_tile(
    frame: np.ndarray,
    faces: List[Dict],
) -> Optional[Dict[tuple[int, int], Tuple[int, int, int, int]]]:
    height, width = frame.shape[:2]
    if len(faces) != 1:
        return None
    try:
        face = faces[0]
        x1 = float(face["x1"])
        y1 = float(face["y1"])
        x2 = float(face["x2"])
        y2 = float(face["y2"])
    except (KeyError, TypeError, ValueError):
        return None
    face_width = x2 - x1
    face_height = y2 - y1
    if (
        face_width <= 0
        or face_height <= 0
        or x1 < width * 0.75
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
    return {(-1, -1): (tile_x1, tile_y1, tile_x2, tile_y2)}


def locate_tile(
    x: float,
    y: float,
    tiles: Dict[tuple[int, int], Tuple[int, int, int, int]],
) -> Optional[tuple[int, int]]:
    for key, (x1, y1, x2, y2) in tiles.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return key
    return None


def associate_faces_with_labels(
    timestamp: float,
    faces: List[Dict],
    labels: Dict[tuple[int, int], tuple[str, float]],
    tiles: Dict[tuple[int, int], Tuple[int, int, int, int]],
) -> List[FaceObservation]:
    occupants: Dict[tuple[int, int], List[Dict]] = defaultdict(list)
    for face in faces:
        try:
            x1 = float(face["x1"])
            y1 = float(face["y1"])
            x2 = float(face["x2"])
            y2 = float(face["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        tile_key = locate_tile(center_x, center_y, tiles)
        if tile_key is not None:
            occupants[tile_key].append(face)

    observations = []
    for tile_key, tile_faces in occupants.items():
        if len(tile_faces) != 1:
            continue
        label = labels.get(tile_key)
        if label is None:
            continue
        name, confidence = label
        track_id = get_track_id(tile_faces[0])
        if track_id is not None:
            try:
                track_id_value = int(track_id)
            except (TypeError, ValueError):
                track_id_value = track_id
            observations.append(FaceObservation(
                timestamp,
                track_id_value,
                name,
                confidence,
                confidence,
                tile_key,
            ))
    return observations


def _parse_tile_ocr(
    tsv_text: str,
    positions: List[tuple[int, int]],
) -> Dict[tuple[int, int], tuple[str, float]]:
    lines = [line for line in tsv_text.splitlines() if line.strip()]
    if len(lines) < 2:
        return {}
    header = lines[0].split("\t")
    try:
        text_index = header.index("text")
        page_index = header.index("page_num")
        conf_index = header.index("conf")
    except ValueError:
        return {}

    page_words: Dict[int, List[tuple[str, float]]] = defaultdict(list)
    for line in lines[1:]:
        fields = line.split("\t")
        if max(text_index, page_index, conf_index) >= len(fields):
            continue
        text = fields[text_index].strip()
        if not text:
            continue
        try:
            page = int(fields[page_index])
            confidence = float(fields[conf_index]) / 100.0
        except (TypeError, ValueError):
            continue
        page_words[page].append((text, confidence))

    labels = {}
    for page, words in page_words.items():
        index = page - 1
        if index < 0 or index >= len(positions):
            continue
        raw = " ".join(word for word, _ in words).strip()
        if raw.endswith("-"):
            continue
        name = " ".join(
            word if word[:1].isupper() else word.title()
            for word in raw.split()
        ).strip()
        name = normalize_text(name)
        confidence = sum(score for _, score in words) / len(words)
        labels[positions[index]] = (name, round(confidence, 3))
    return labels


def identify_segment(
    segment: Dict,
    observations: List[FaceObservation],
    positions: List[FacePosition],
    sample_interval: float,
) -> tuple[str, float]:
    track_id = get_track_id(segment)
    if track_id is None:
        return "Unknown", 0.0

    start = segment_start(segment)
    end = segment_end(segment)
    if start is None or end is None:
        return "Unknown", 0.0

    track_observations = [
        item
        for item in observations
        if str(item.track_id) == str(track_id)
    ]
    track_positions = [
        item
        for item in positions
        if str(item.track_id) == str(track_id)
    ]
    if not track_observations:
        return "Unknown", 0.0

    nearby = [
        item
        for item in track_observations
        if start - sample_interval <= item.timestamp <= end + sample_interval
    ]
    if not nearby:
        nearby = sorted(
            track_observations,
            key=lambda item: (
                abs(item.timestamp - (start + end) / 2),
            ),
        )[:1]

    tiles = {item.tile for item in track_positions}
    if len(track_positions) >= 2 and len(tiles) > 1:
        return "Unknown", 0.0
    if tiles:
        own_names: Dict[str, int] = defaultdict(int)
        other_names: Dict[str, int] = defaultdict(int)
        for item in observations:
            if item.tile not in tiles:
                continue
            if str(item.track_id) == str(track_id):
                own_names[item.name] += 1
            else:
                other_names[item.name] += 1
        if (
            own_names
            and other_names
            and not set(own_names).intersection(set(other_names))
            and sum(other_names.values()) > sum(own_names.values())
        ):
            return "Unknown", 0.0

    names: Dict[str, float] = defaultdict(float)
    for item in nearby:
        names[item.name] += item.confidence
    if not names:
        return "Unknown", 0.0
    ranked = sorted(names.items(), key=lambda item: (-item[1], item[0]))
    name, confidence = ranked[0]
    normalized = round(
        min(1.0, confidence / max(1.0, len(nearby))),
        3,
    )
    if normalized < MIN_FINAL_CONFIDENCE:
        return "Unknown", 0.0
    return name, normalized


# ============================================================
# FACE BOX PARSING
# ============================================================

def get_face_box(
    prediction: Dict,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Reads face coordinates directly from TalkNet.
    """

    required = [
        "x1",
        "y1",
        "x2",
        "y2",
    ]

    if not all(
        key in prediction
        for key in required
    ):
        return None

    try:

        return (
            float(prediction["x1"]),
            float(prediction["y1"]),
            float(prediction["x2"]),
            float(prediction["y2"]),
        )

    except (TypeError, ValueError):

        return None


def get_track_id(
    prediction: Dict,
) -> Optional[str]:

    value = get_value(
        prediction,
        [
            "track_id",
            "face_id",
            "speaker_id",
            "id",
        ],
    )

    if value is None:
        return None

    return str(value)


def get_prediction_time(
    prediction: Dict,
) -> Optional[float]:

    value = prediction.get(
        "timestamp_seconds"
    )

    if value is None:
        value = prediction.get("timestamp")

    if value is None:
        return None

    try:
        return float(value)

    except (TypeError, ValueError):

        return None


# ============================================================
# PREDICTION NORMALIZATION
# ============================================================

def normalize_predictions(
    data: Dict,
) -> List[Dict]:
    """
    Converts the TalkNet structure:

        frames[]
            timestamp_seconds
            faces[]
                track_id
                speaking
                x1, y1, x2, y2

    Into individual face prediction records.
    """

    if not isinstance(data, dict):

        raise ValueError(
            "Expected TalkNet JSON root to be a dictionary."
        )

    frames = data.get("frames")

    if not isinstance(frames, list):

        raise ValueError(
            "TalkNet JSON does not contain a frames list."
        )

    predictions = []

    for frame in frames:

        timestamp = frame.get(
            "timestamp_seconds"
        )

        frame_number = frame.get(
            "frame_number"
        )

        for face in frame.get("faces", []):

            prediction = dict(face)

            prediction["timestamp_seconds"] = timestamp

            prediction["frame_number"] = frame_number

            predictions.append(prediction)

    return predictions


# ============================================================
# TIMESTAMP NORMALIZATION
# ============================================================

def normalize_segments(
    data: Any,
) -> List[Dict]:

    if isinstance(data, list):

        return data

    if isinstance(data, dict):

        for key in [
            "speaker_intervals",
            "segments",
            "intervals",
            "timestamps",
        ]:

            if isinstance(data.get(key), list):

                return data[key]

    raise ValueError(
        "Could not find timestamp segments in timestamp JSON."
    )


def segment_start(
    segment: Dict,
) -> Optional[float]:

    value = get_value(
        segment,
        [
            "start_seconds",
            "start",
            "start_time",
        ],
    )

    try:

        return float(value) if value is not None else None

    except (TypeError, ValueError):

        return None


def segment_end(
    segment: Dict,
) -> Optional[float]:

    value = get_value(
        segment,
        [
            "end_seconds",
            "end",
            "end_time",
        ],
    )

    try:

        return float(value) if value is not None else None

    except (TypeError, ValueError):

        return None


def segment_track_id(
    segment: Dict,
) -> Optional[str]:

    return get_track_id(segment)


# ============================================================
# FACE CENTER TO TILE MAPPING
# ============================================================

def find_tile_for_face(
    face_box: Tuple[float, float, float, float],
    tiles: List[Dict],
) -> Optional[Dict]:

    x1, y1, x2, y2 = face_box

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    for tile in tiles:

        if (
            tile["x1"] <= center_x <= tile["x2"]
            and tile["y1"] <= center_y <= tile["y2"]
        ):

            return tile

    return None


# ============================================================
# OCR LABEL CROP
# ============================================================

def crop_participant_label(
    frame: np.ndarray,
    tile: Dict,
) -> Optional[np.ndarray]:

    x1 = tile["x1"]
    y1 = tile["y1"]
    x2 = tile["x2"]
    y2 = tile["y2"]

    tile_image = frame[y1:y2, x1:x2]

    if tile_image.size == 0:
        return None

    height, width = tile_image.shape[:2]

    label_start = int(
        height * LABEL_CROP_START
    )

    label_crop = tile_image[label_start:, :]

    if label_crop.size == 0:
        return None

    # Add a small border.
    label_crop = cv2.copyMakeBorder(
        label_crop,
        8,
        8,
        8,
        8,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    # Upscale for better OCR recognition.
    label_crop = cv2.resize(
        label_crop,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC,
    )

    if len(label_crop.shape) == 2:

        label_crop = cv2.cvtColor(
            label_crop,
            cv2.COLOR_GRAY2BGR,
        )

    return label_crop


# ============================================================
# OCR ONE TILE
# ============================================================

def ocr_one_tile(
    ocr,
    label_crop: np.ndarray,
    engine: str = "paddle",
) -> Optional[Tuple[str, float]]:

    if engine not in {"paddle", "easyocr"}:
        raise ValueError(f"Unsupported OCR engine: {engine}")

    try:
        if engine == "easyocr":
            result = ocr.readtext(label_crop, detail=1)
            text_scores = easyocr_result_to_text_scores(result)
            min_score = 0.0
        else:
            result = ocr.predict(input=label_crop)
            text_scores = result_to_text_scores(result)
            min_score = MIN_OCR_SCORE

        return extract_best_name(
            text_scores,
            min_score=min_score,
        )

    except Exception as exc:

        logger.warning(
            "OCR prediction failed: %s",
            str(exc),
        )

        return None


# ============================================================
# SAMPLE FRAME GENERATION
# ============================================================

def make_sample_frames(
    segments: List[Dict],
    predictions: List[Dict],
    sample_interval: float,
    end_seconds: Optional[float] = None,
) -> List[float]:

    sample_times = set()

    # Add samples around each original segment.
    for segment in segments:

        start = segment_start(segment)
        end = segment_end(segment)

        if (
            start is None
            or end is None
            or end <= start
        ):
            continue

        sample_times.add(
            round(start + 0.20, 3)
        )

        sample_times.add(
            round((start + end) / 2, 3)
        )

        sample_times.add(
            round(max(start, end - 0.20), 3)
        )

    # Add regular samples.
    if predictions:

        prediction_times = [
            get_prediction_time(item)
            for item in predictions
        ]

        prediction_times = [
            value
            for value in prediction_times
            if value is not None
        ]

        if prediction_times:

            max_time = max(prediction_times)

            if end_seconds is not None:

                max_time = min(
                    max_time,
                    end_seconds,
                )

            current = 0.0

            while current <= max_time:

                sample_times.add(
                    round(current, 3)
                )

                current += sample_interval

    # Restrict sampling to the requested duration.
    if end_seconds is not None:

        sample_times = {
            value
            for value in sample_times
            if value <= end_seconds
        }

    return sorted(sample_times)


# ============================================================
# FIND ACTIVE FACE AT A GIVEN TIME
# ============================================================

def find_active_faces(
    predictions: List[Dict],
    timestamp: float,
    tolerance: float = 0.10,
) -> List[Dict]:
    """
    Select the closest active TalkNet prediction for each track
    near the requested timestamp.

    Only one prediction per track is returned at a given
    sample timestamp.
    """

    best_by_track = {}

    for prediction in predictions:

        prediction_time = get_prediction_time(
            prediction
        )

        if prediction_time is None:
            continue

        time_difference = abs(
            prediction_time - timestamp
        )

        if time_difference > tolerance:
            continue

        if prediction.get("speaking") is not True:
            continue

        face_box = get_face_box(
            prediction
        )

        track_id = get_track_id(
            prediction
        )

        if face_box is None or track_id is None:
            continue

        existing = best_by_track.get(
            track_id
        )

        if (
            existing is None
            or time_difference < existing["time_difference"]
        ):

            best_by_track[track_id] = {
                "track_id": track_id,
                "face_box": face_box,
                "prediction": prediction,
                "time_difference": time_difference,
            }

    return [
        {
            "track_id": item["track_id"],
            "face_box": item["face_box"],
            "prediction": item["prediction"],
        }
        for item in best_by_track.values()
    ]


# ============================================================
# OBSERVATION CLUSTERING
# ============================================================

def names_are_similar(
    name_a: str,
    name_b: str,
) -> bool:

    return (
        SequenceMatcher(
            None,
            normalize_name(name_a),
            normalize_name(name_b),
        ).ratio()
        >= NAME_SIMILARITY_THRESHOLD
    )


def choose_name(
    observations: List[Dict],
) -> Optional[Dict]:

    if not observations:
        return None

    clusters = []

    for observation in observations:

        name = observation["name"]

        matched = False

        for cluster in clusters:

            if names_are_similar(
                name,
                cluster["representative"],
            ):

                cluster["observations"].append(
                    observation
                )

                matched = True

                break

        if not matched:

            clusters.append({
                "representative": name,
                "observations": [observation],
            })

    candidates = []

    for cluster in clusters:

        items = cluster["observations"]

        if len(items) < MIN_NAME_OBSERVATIONS:
            continue

        average_score = sum(
            item["score"]
            for item in items
        ) / len(items)

        frequency = len(items)

        confidence = (
            average_score * 0.7
            + min(frequency / 5, 1.0) * 0.3
        )

        if confidence < MIN_FINAL_CONFIDENCE:
            continue

        name_counts = Counter(
            item["name"]
            for item in items
        )

        best_name = name_counts.most_common(1)[0][0]

        candidates.append({
            "name": best_name,
            "confidence": round(
                confidence,
                4,
            ),
            "observations": frequency,
        })

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item["confidence"],
            item["observations"],
        ),
        reverse=True,
    )

    return candidates[0]


# ============================================================
# CHRONOLOGICAL TIMELINE
# ============================================================

def sort_timeline(
    intervals: List[Dict],
) -> List[Dict]:
    """
    Sorts segments chronologically without changing their
    original start/end values or merging overlapping segments.
    """

    return sorted(
        intervals,
        key=lambda item: (
            float(
                segment_start(item)
                if segment_start(item) is not None
                else float("inf")
            ),
            float(
                segment_end(item)
                if segment_end(item) is not None
                else float("inf")
            ),
            str(item.get("track_id", "")),
        ),
    )


# ============================================================
# CSV OUTPUT
# ============================================================

def csv_value(value: Any) -> Any:
    """
    Converts nested values to JSON strings so that original
    metadata can also be preserved in the CSV.
    """

    if isinstance(value, (dict, list)):

        return json.dumps(
            value,
            ensure_ascii=False,
        )

    return value


def save_csv(
    output_path: Path,
    timeline: List[Dict],
):
    """
    Dynamically includes all fields found in the timeline.

    This preserves original timestamp fields and metadata,
    rather than exporting only a fixed selection.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    preferred_fields = [
        "start_seconds",
        "end_seconds",
        "start_timestamp",
        "end_timestamp",
        "duration_seconds",
        "track_id",
        "speaker_name",
        "confidence",
        "status",
        "reason",
    ]

    all_fields = set()

    for item in timeline:
        all_fields.update(item.keys())

    remaining_fields = sorted(
        all_fields - set(preferred_fields)
    )

    fieldnames = [
        field
        for field in preferred_fields
        if field in all_fields
    ] + remaining_fields

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for item in sort_timeline(timeline):

            row = {
                key: csv_value(value)
                for key, value in item.items()
            }

            writer.writerow(row)

    logger.info(
        "CSV saved with %d columns.",
        len(fieldnames),
    )


# ============================================================
# MAIN PROCESSING
# ============================================================

def generate_named_timestamps(
    sample_interval: float = DEFAULT_SAMPLE_INTERVAL,
    end_seconds: Optional[float] = None,
    output_json: Optional[Path] = None,
):

    start_clock = time.perf_counter()

    output_json = output_json or OUTPUT_JSON

    logger.info(
        "Starting speaker-name identification."
    )

    logger.info(
        "Video: %s",
        VIDEO_PATH,
    )

    logger.info(
        "TalkNet predictions: %s",
        TALKNET_PREDICTIONS,
    )

    logger.info(
        "Timestamp JSON: %s",
        TIMESTAMP_JSON,
    )

    # --------------------------------------------------------
    # Check inputs
    # --------------------------------------------------------

    for path in [
        VIDEO_PATH,
        TALKNET_PREDICTIONS,
        TIMESTAMP_JSON,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    # --------------------------------------------------------
    # Load original data
    # --------------------------------------------------------

    prediction_data = load_json(
        TALKNET_PREDICTIONS
    )

    timestamp_data = load_json(
        TIMESTAMP_JSON
    )

    predictions = normalize_predictions(
        prediction_data
    )

    original_segments = normalize_segments(
        timestamp_data
    )

    logger.info(
        "Loaded %d TalkNet prediction records.",
        len(predictions),
    )

    logger.info(
        "Loaded %d original timestamp segments.",
        len(original_segments),
    )

    # --------------------------------------------------------
    # Preserve source segment data
    # --------------------------------------------------------

    # Copy each segment so no original field is modified.
    original_segments = [
        dict(segment)
        for segment in original_segments
    ]

    # For a limited-duration test, only include segments
    # that start within the requested duration.
    #
    # Original segment start/end values are NOT clipped.
    #
    # Example:
    # A segment starting at 59.8 and ending at 60.7
    # remains 59.8 - 60.7 in the output.

    if end_seconds is not None:

        segments = [
            segment
            for segment in original_segments
            if (
                segment_start(segment) is not None
                and segment_start(segment) <= end_seconds
            )
        ]

        logger.info(
            "Limited-duration processing: %.2f seconds.",
            end_seconds,
        )

        logger.info(
            "Segments included in this run: %d / %d",
            len(segments),
            len(original_segments),
        )

    else:

        segments = original_segments

    if not segments:

        raise ValueError(
            "No timestamp segments available for the requested "
            "processing duration."
        )

    # --------------------------------------------------------
    # Validate prediction fields
    # --------------------------------------------------------

    valid_predictions = [
        item
        for item in predictions
        if (
            get_prediction_time(item) is not None
            and get_face_box(item) is not None
            and get_track_id(item) is not None
        )
    ]

    if not valid_predictions:

        raise ValueError(
            "No usable TalkNet face predictions found."
        )

    predictions = valid_predictions

    logger.info(
        "Valid TalkNet face predictions: %d",
        len(predictions),
    )

    # --------------------------------------------------------
    # Validate timestamp track IDs
    # --------------------------------------------------------

    prediction_track_ids = {
        get_track_id(item)
        for item in predictions
    }

    missing_track_ids = []

    for segment in segments:

        track_id = segment_track_id(segment)

        if (
            track_id is None
            or track_id not in prediction_track_ids
        ):

            missing_track_ids.append(
                track_id
            )

    if missing_track_ids:

        logger.warning(
            "%d timestamp segments have no matching "
            "TalkNet track ID.",
            len(missing_track_ids),
        )

    else:

        logger.info(
            "All timestamp track IDs exist in TalkNet predictions."
        )

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    total_frames = cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )

    duration = (
        total_frames / fps
        if fps and fps > 0
        else None
    )

    logger.info(
        "Video FPS: %s",
        fps,
    )

    logger.info(
        "Video duration: %s",
        duration,
    )

    # --------------------------------------------------------
    # Initialize OCR
    # --------------------------------------------------------

    ocr = initialize_ocr()

    # --------------------------------------------------------
    # Generate sample timestamps
    # --------------------------------------------------------

    sample_times = make_sample_frames(
        segments,
        predictions,
        sample_interval,
        end_seconds,
    )

    logger.info(
        "Generated %d sample timestamps.",
        len(sample_times),
    )

    # --------------------------------------------------------
    # Observation storage
    # --------------------------------------------------------

    observations_by_track = defaultdict(list)

    stats = {
        "source_segments": len(original_segments),
        "segments_processed": len(segments),
        "sampled_frames": 0,
        "frames_without_active_face": 0,
        "frames_without_matching_tile": 0,
        "ocr_calls": 0,
        "ocr_no_name_results": 0,
        "ocr_diagnostic_images": 0,
    }

    DIAGNOSTIC_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Process sample frames
    # --------------------------------------------------------

    for index, timestamp in enumerate(
        sample_times,
        start=1,
    ):

        frame_number = (
            int(timestamp * fps)
            if fps and fps > 0
            else 0
        )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp * 1000,
        )

        success, frame = cap.read()

        if not success:
            continue

        stats["sampled_frames"] += 1

        active_faces = find_active_faces(
            predictions,
            timestamp,
        )

        if not active_faces:

            stats["frames_without_active_face"] += 1

            continue

        tiles = detect_tiles(frame)

        if not tiles:
            continue

        # ----------------------------------------------------
        # Process each active participant face
        # ----------------------------------------------------

        for active_face in active_faces:

            tile = find_tile_for_face(
                active_face["face_box"],
                tiles,
            )

            if tile is None:

                stats["frames_without_matching_tile"] += 1

                continue

            label_crop = crop_participant_label(
                frame,
                tile,
            )

            if label_crop is None:
                continue

            track_id = active_face["track_id"]

            stats["ocr_calls"] += 1

            # ------------------------------------------------
            # Save diagnostic images
            # ------------------------------------------------

            if (
                stats["ocr_diagnostic_images"]
                < MAX_DIAGNOSTIC_IMAGES
            ):

                diagnostic_path = (
                    DIAGNOSTIC_DIR
                    / (
                        f"sample_{index}_"
                        f"frame_{frame_number}_"
                        f"track_{track_id}_"
                        f"time_{timestamp:.3f}.jpg"
                    )
                )

                cv2.imwrite(
                    str(diagnostic_path),
                    label_crop,
                )

                stats["ocr_diagnostic_images"] += 1

            # ------------------------------------------------
            # Run OCR
            # ------------------------------------------------

            result = ocr_one_tile(
                ocr,
                label_crop,
            )

            if result is None:

                stats["ocr_no_name_results"] += 1

                continue

            name, score = result

            observations_by_track[track_id].append({
                "timestamp": timestamp,
                "name": name,
                "score": score,
            })

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if (
                stats["ocr_calls"] % PROGRESS_EVERY == 0
            ):

                elapsed = (
                    time.perf_counter() - start_clock
                )

                logger.info(
                    "Progress: %d/%d sample times | "
                    "OCR calls: %d | elapsed: %.1f seconds",
                    index,
                    len(sample_times),
                    stats["ocr_calls"],
                    elapsed,
                )

    cap.release()

    # --------------------------------------------------------
    # Resolve names for each TalkNet track
    # --------------------------------------------------------

    resolved_names = {}

    logger.info(
        "Resolving participant names..."
    )

    for track_id, observations in observations_by_track.items():

        selected = choose_name(
            observations
        )

        if selected:

            resolved_names[track_id] = selected

            logger.info(
                "Track %s -> %s "
                "(confidence %.2f, observations %d)",
                track_id,
                selected["name"],
                selected["confidence"],
                selected["observations"],
            )

        else:

            logger.info(
                "Track %s -> unresolved "
                "(%d OCR observations)",
                track_id,
                len(observations),
            )

    # --------------------------------------------------------
    # Build identified and unresolved intervals
    # --------------------------------------------------------

    identified_intervals = []

    unresolved_intervals = []

    for segment in segments:

        start = segment_start(segment)

        end = segment_end(segment)

        track_id = segment_track_id(segment)

        # ----------------------------------------------------
        # Invalid source segment
        # ----------------------------------------------------

        if (
            start is None
            or end is None
            or end <= start
            or track_id is None
        ):

            unresolved_intervals.append({
                **segment,
                "speaker_name": None,
                "confidence": 0.0,
                "status": "unresolved",
                "reason": (
                    "Invalid timestamp or missing track ID"
                ),
            })

            continue

        # ----------------------------------------------------
        # Look up the name
        # ----------------------------------------------------

        selected = resolved_names.get(
            track_id
        )

        if selected:

            # Keep every original field.
            # Do not replace the original track_id type.

            identified_intervals.append({
                **segment,
                "speaker_name": selected["name"],
                "confidence": selected["confidence"],
                "status": "identified",
                "name_observations": selected["observations"],
            })

        else:

            unresolved_intervals.append({
                **segment,
                "speaker_name": None,
                "confidence": 0.0,
                "status": "unresolved",
                "reason": (
                    "Insufficient repeated OCR observations"
                ),
            })

    # --------------------------------------------------------
    # DO NOT MERGE ORIGINAL SEGMENTS
    # --------------------------------------------------------

    # Original TalkNet timestamps are preserved.
    #
    # Overlapping segments are valid and must remain separate.
    #
    # No call to merge_adjacent_same_name() is made.

    # --------------------------------------------------------
    # Build unified chronological timeline
    # --------------------------------------------------------

    timeline = (
        identified_intervals
        + unresolved_intervals
    )

    timeline = sort_timeline(
        timeline
    )

    # --------------------------------------------------------
    # Preserve original TalkNet metadata
    # --------------------------------------------------------

    source_prediction_metadata = {
        key: value
        for key, value in prediction_data.items()
        if key != "frames"
    }

    # --------------------------------------------------------
    # Output JSON
    # --------------------------------------------------------

    output_data = {
        "video_path": str(VIDEO_PATH),

        "source_predictions": str(
            TALKNET_PREDICTIONS
        ),

        "source_timestamps": str(
            TIMESTAMP_JSON
        ),

        "ocr_engine": "PaddleOCR 3.7.0",

        "ocr_device": "cpu",

        "processing_scope": {
            "requested_end_seconds": end_seconds,
            "sample_interval_seconds": sample_interval,
            "source_segment_count": len(original_segments),
            "processed_segment_count": len(segments),
        },

        "source_prediction_metadata": (
            source_prediction_metadata
        ),

        "speaker_intervals": identified_intervals,

        "unresolved_intervals": unresolved_intervals,

        "timeline": timeline,

        "resolved_track_names": resolved_names,

        "statistics": {
            **stats,

            "identified_intervals": len(
                identified_intervals
            ),

            "unresolved_intervals": len(
                unresolved_intervals
            ),

            "timeline_segments": len(
                timeline
            ),

            "identified_tracks": len(
                resolved_names
            ),

            "total_tracks_observed": len(
                observations_by_track
            ),

            "processing_seconds": round(
                time.perf_counter() - start_clock,
                2,
            ),
        },
    }

    save_json(
        output_json,
        output_data,
    )

    # --------------------------------------------------------
    # Output CSV
    # --------------------------------------------------------

    csv_path = output_json.with_suffix(
        ".csv"
    )

    save_csv(
        csv_path,
        timeline,
    )

    # --------------------------------------------------------
    # Final consistency checks
    # --------------------------------------------------------

    assert (
        len(timeline)
        == len(identified_intervals)
        + len(unresolved_intervals)
    ), "Timeline segment count mismatch."

    assert (
        len(timeline)
        == len(segments)
    ), "Some source timestamp segments were lost."

    original_track_ids = [
        segment.get("track_id")
        for segment in segments
    ]

    output_track_ids = [
        segment.get("track_id")
        for segment in timeline
    ]

    assert Counter(
        map(str, original_track_ids)
    ) == Counter(
        map(str, output_track_ids)
    ), "Original track IDs do not match output track IDs."

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    elapsed = (
        time.perf_counter() - start_clock
    )

    logger.info("=" * 60)

    logger.info(
        "SPEAKER NAME IDENTIFICATION COMPLETED"
    )

    logger.info("=" * 60)

    logger.info(
        "Original source segments: %d",
        len(original_segments),
    )

    logger.info(
        "Segments processed: %d",
        len(segments),
    )

    logger.info(
        "Identified intervals: %d",
        len(identified_intervals),
    )

    logger.info(
        "Unresolved intervals: %d",
        len(unresolved_intervals),
    )

    logger.info(
        "Timeline intervals: %d",
        len(timeline),
    )

    logger.info(
        "Identified tracks: %d",
        len(resolved_names),
    )

    logger.info(
        "Sampled frames: %d",
        stats["sampled_frames"],
    )

    logger.info(
        "Frames without active face: %d",
        stats["frames_without_active_face"],
    )

    logger.info(
        "Frames without matching tile: %d",
        stats["frames_without_matching_tile"],
    )

    logger.info(
        "PaddleOCR calls: %d",
        stats["ocr_calls"],
    )

    logger.info(
        "OCR results without usable names: %d",
        stats["ocr_no_name_results"],
    )

    logger.info(
        "Processing time: %.2f seconds",
        elapsed,
    )

    logger.info(
        "JSON saved: %s",
        output_json,
    )

    logger.info(
        "CSV saved: %s",
        csv_path,
    )

    logger.info(
        "Diagnostics saved: %s",
        DIAGNOSTIC_DIR,
    )

    logger.info("=" * 60)

    return output_data


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Identify Zoho meeting participant names "
            "using TalkNet predictions and PaddleOCR."
        )
    )

    parser.add_argument(
        "--sample-interval",
        type=float,
        default=DEFAULT_SAMPLE_INTERVAL,
        help=(
            "Regular OCR sampling interval in seconds."
        ),
    )

    parser.add_argument(
        "--end-seconds",
        type=float,
        default=None,
        help=(
            "Optional video processing end time."
        ),
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help=(
            "Optional output JSON path."
        ),
    )

    args = parser.parse_args()

    if args.sample_interval <= 0:

        parser.error(
            "--sample-interval must be greater than zero"
        )

    if (
        args.end_seconds is not None
        and args.end_seconds <= 0
    ):

        parser.error(
            "--end-seconds must be greater than zero"
        )

    output_path = (
        Path(args.output_json)
        if args.output_json
        else OUTPUT_JSON
    )

    generate_named_timestamps(
        sample_interval=args.sample_interval,
        end_seconds=args.end_seconds,
        output_json=output_path,
    )


if __name__ == "__main__":

    main()
