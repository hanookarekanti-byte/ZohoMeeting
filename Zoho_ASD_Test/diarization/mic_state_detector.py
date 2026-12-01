from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DIARIZATION_DIR = Path(__file__).resolve().parent
DIAGNOSTICS_DIR = DIARIZATION_DIR / "diagnostics"
TEMPLATES_DIR = DIARIZATION_DIR / "templates"
MIC_ICON_TEMPLATE_PATH = TEMPLATES_DIR / "slashed_mic.png"
CAMERA_ICON_TEMPLATE_PATH = TEMPLATES_DIR / "camera_off.png"
DEFAULT_OUTPUT_PATH = DIARIZATION_DIR / "mic_state_timeline.json"
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

import identify_speaker_names as mapping
from diarization.run_talknet_speech_windows import build_speech_windows
from diarization.tesseract_frame_ocr import OCRLine, TesseractFrameOCR
from diarization.time_format import format_timestamp


DEFAULT_FPS = 2.0
TALKNET_PADDING_SECONDS = 0.6
TALKNET_MERGE_GAP_SECONDS = 0.8
CAMERA_MOTION_THRESHOLD = 0.05
ICON_MATCH_THRESHOLD = 0.76
LARGE_FRAME_CHANGE_THRESHOLD = 35.0
NAME_REFRESH_SECONDS = 3.0
NAME_NEIGHBOR_SECONDS = 5.0
OCR_RETRY_SCORE = 0.78
LOW_CONFIDENCE_THRESHOLD = 0.7
MIN_TESSERACT_WORD_SCORE = 0.2
DENSE_SCREEN_TILE_MIN_LINES = 8
DENSE_SCREEN_TILE_LINE_MULTIPLIER = 3
LOG = logging.getLogger("mic_state_detector")


def _name_key(value: str) -> str:
    cleaned = re.sub(r"(?:\.{2,}|…+)\s*$", "", value.strip())
    return re.sub(r"[^a-z0-9]", "", cleaned.casefold())


def _name_is_truncated(value: str) -> bool:
    return bool(re.search(r"(?:\.{2,}|…+)\s*$", value.strip()))


def resolve_names(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observed: list[dict[str, Any]] = []
    unique_names: dict[str, tuple[str, float, bool]] = {}
    for sample in samples:
        for tile in sample["tiles"]:
            raw_name = tile.get("raw_name")
            if not raw_name:
                continue
            key = _name_key(raw_name)
            if not key:
                continue
            candidate = (
                mapping.normalize_text(raw_name.rstrip(".… ")),
                float(tile.get("ocr_confidence", 0.0)),
                _name_is_truncated(raw_name),
            )
            previous = unique_names.get(key)
            if previous is None or (
                len(candidate[0]) > len(previous[0])
                or (
                    len(candidate[0]) == len(previous[0])
                    and candidate[1] > previous[1]
                )
            ):
                unique_names[key] = candidate
            observed.append({
                "sample": sample,
                "tile": tile,
                "key": key,
                "raw_name": raw_name,
            })

    keys = list(unique_names)
    canonical_by_key: dict[str, str] = {}
    for key in keys:
        related = []
        for other in keys:
            shorter, longer = sorted((key, other), key=len)
            minimum_prefix = 3 if (
                unique_names[key][2] or unique_names[other][2]
            ) else 7
            if key == other or (
                len(shorter) >= minimum_prefix and longer.startswith(shorter)
            ):
                related.append(other)
        canonical_key = max(
            related,
            key=lambda item: (
                not unique_names[item][2],
                unique_names[item][1],
                len(item),
            ),
        )
        canonical_by_key[key] = unique_names[canonical_key][0]

    name_registry: dict[
        tuple[tuple[Any, ...], tuple[int, int]],
        list[tuple[float, str]],
    ] = defaultdict(list)
    for item in observed:
        canonical = canonical_by_key[item["key"]]
        item["tile"]["name"] = canonical
        item["tile"]["name_unresolved"] = False
        registry_key = (
            item["sample"]["layout_signature"],
            item["tile"]["position"],
        )
        name_registry[registry_key].append((
            float(item["sample"]["timestamp"]),
            canonical,
        ))
    registry_times = {}
    for key, records in name_registry.items():
        records.sort()
        registry_times[key] = [record[0] for record in records]

    for sample in samples:
        for tile in sample["tiles"]:
            if tile.get("name"):
                continue
            position = tile["position"]
            registry_key = (sample["layout_signature"], position)
            records = name_registry.get(registry_key, [])
            times = registry_times.get(registry_key, [])
            timestamp = float(sample["timestamp"])
            left = bisect_left(times, timestamp - NAME_NEIGHBOR_SECONDS)
            right = bisect_right(times, timestamp + NAME_NEIGHBOR_SECONDS)
            candidates = [
                (abs(record_time - timestamp), name)
                for record_time, name in records[left:right]
            ]
            if candidates:
                nearest_distance = min(item[0] for item in candidates)
                nearest_names = {
                    name
                    for distance, name in candidates
                    if abs(distance - nearest_distance) < 1e-6
                }
                if len(nearest_names) == 1:
                    tile["name"] = nearest_names.pop()
                    tile["name_unresolved"] = False
                    continue

            row, column = position
            tile["name"] = f"Tile_{row}_{column}"
            tile["name_unresolved"] = True

    return samples


@lru_cache(maxsize=1)
def _load_icon_templates() -> tuple[np.ndarray, np.ndarray]:
    mic_template = cv2.imread(
        str(MIC_ICON_TEMPLATE_PATH),
        cv2.IMREAD_GRAYSCALE,
    )
    camera_template = cv2.imread(
        str(CAMERA_ICON_TEMPLATE_PATH),
        cv2.IMREAD_GRAYSCALE,
    )
    if mic_template is None:
        raise FileNotFoundError(f"Mic icon template not found: {MIC_ICON_TEMPLATE_PATH}")
    if camera_template is None:
        raise FileNotFoundError(
            f"Camera icon template not found: {CAMERA_ICON_TEMPLATE_PATH}"
        )
    _, mic_template = cv2.threshold(mic_template, 145, 255, cv2.THRESH_BINARY)
    _, camera_template = cv2.threshold(
        camera_template,
        145,
        255,
        cv2.THRESH_BINARY,
    )
    return mic_template, camera_template


def _match_icon_template(
    gray_crop: np.ndarray,
    text_box: tuple[int, int, int, int],
    template: np.ndarray,
    *,
    slot_offset: float,
    slot_width: float,
) -> float:
    text_x2 = text_box[2]
    text_height = max(8, text_box[3] - text_box[1])
    x1 = max(0, round(text_x2 + text_height * slot_offset))
    x2 = min(gray_crop.shape[1], round(x1 + text_height * slot_width))
    y1 = max(0, round(text_box[1] - text_height * 0.25))
    y2 = min(gray_crop.shape[0], round(text_box[3] + text_height * 0.25))
    if x2 <= x1 or y2 <= y1:
        return 0.0

    _, slot = cv2.threshold(gray_crop[y1:y2, x1:x2], 145, 255, cv2.THRESH_BINARY)
    best_score = 0.0
    for relative_height in np.linspace(0.65, 1.65, 21):
        scale = (text_height * float(relative_height)) / template.shape[0]
        scaled_width = max(1, round(template.shape[1] * scale))
        scaled_height = max(1, round(template.shape[0] * scale))
        if scaled_width > slot.shape[1] or scaled_height > slot.shape[0]:
            continue
        scaled_template = cv2.resize(
            template,
            (scaled_width, scaled_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
        result = cv2.matchTemplate(
            slot,
            scaled_template,
            cv2.TM_CCOEFF_NORMED,
        )
        best_score = max(best_score, float(result.max()))
    return max(0.0, best_score)


def _has_name_strip(label_crop: np.ndarray) -> bool:
    if label_crop.size == 0:
        return False
    gray = cv2.cvtColor(label_crop, cv2.COLOR_BGR2GRAY)
    band_height = max(8, gray.shape[0] // 8)
    first_y = max(0, gray.shape[0] // 3)
    last_y = max(first_y + 1, gray.shape[0] - band_height)
    for y in range(first_y, last_y, max(1, band_height // 2)):
        band = gray[y:y + band_height, :]
        above = gray[max(0, y - band_height):y, :]
        if band.size == 0 or above.size == 0:
            continue
        dark_fraction = float(np.mean(band < 95))
        if (
            dark_fraction >= 0.62
            and float(band.mean()) <= 90
            and float(above.mean()) - float(band.mean()) >= 12
        ):
            return True
    return False


def _is_tile_strip_inside_frame(
    frame: np.ndarray,
    tile: dict[str, int],
) -> bool:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = (
        tile["x1"],
        tile["y1"],
        tile["x2"],
        tile["y2"],
    )
    if not (0 <= x1 < x2 <= frame_width and 0 <= y1 < y2 <= frame_height):
        return False
    strip_y = y1 + int((y2 - y1) * mapping.LABEL_CROP_START)
    return y1 <= strip_y < y2 and y2 <= frame_height


def classify_icon_slots(
    label_crop: np.ndarray | None,
    text_box: tuple[int, int, int, int] | None,
    *,
    validated: bool,
) -> tuple[bool | None, bool | None, float | None, float | None]:
    if label_crop is None or label_crop.size == 0 or not validated or text_box is None:
        return None, None, None, None

    gray = cv2.cvtColor(label_crop, cv2.COLOR_BGR2GRAY)
    mic_template, camera_template = _load_icon_templates()
    mic_score = _match_icon_template(
        gray,
        text_box,
        mic_template,
        slot_offset=0.1,
        slot_width=2.4,
    )
    camera_score = _match_icon_template(
        gray,
        text_box,
        camera_template,
        slot_offset=0.3,
        slot_width=4.7,
    )
    return (
        mic_score >= ICON_MATCH_THRESHOLD,
        camera_score >= ICON_MATCH_THRESHOLD,
        mic_score,
        camera_score,
    )


def _verify_icon_states(
    samples: list[dict[str, Any]],
    sample_step: float,
) -> None:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        for tile in sample["tiles"]:
            if (
                tile.get("name_unresolved") is False
                and tile.get("name")
            ):
                group_key = (
                    sample["window_index"],
                    "name",
                    tile["name"],
                )
            else:
                group_key = (
                    sample["window_index"],
                    "layout",
                    tile["layout_id"],
                    tile["position"],
                )
            grouped[group_key].append(tile)

    for records in grouped.values():
        records.sort(key=lambda item: item["timestamp"])
        for index, tile in enumerate(records):
            tile["mic_on"] = None
            tile["camera_on"] = None
            tile["mic_confidence"] = 0.0
            tile["camera_confidence"] = 0.0
            tile["mic_icon_agreement"] = 0.0
            tile["camera_icon_agreement"] = 0.0
            tile["mic_icon_samples"] = 0
            tile["camera_icon_samples"] = 0
            if len(records) < 3:
                tile["icon_disagreement"] = True
                continue
            start = min(max(0, index - 1), len(records) - 3)
            neighbors = records[start:start + 3]
            if any(
                current["timestamp"] - previous["timestamp"] > sample_step * 1.5
                for previous, current in zip(neighbors, neighbors[1:])
            ):
                tile["icon_disagreement"] = True
                continue
            tile["icon_disagreement"] = False
            for (
                state_key,
                found_key,
                confidence_key,
                agreement_key,
                samples_key,
            ) in (
                (
                    "mic_on",
                    "mic_icon_found",
                    "mic_confidence",
                    "mic_icon_agreement",
                    "mic_icon_samples",
                ),
                (
                    "camera_on",
                    "camera_icon_found",
                    "camera_confidence",
                    "camera_icon_agreement",
                    "camera_icon_samples",
                ),
            ):
                found_states = [item[found_key] for item in neighbors]
                if not all(isinstance(state, bool) for state in found_states):
                    tile["icon_disagreement"] = True
                    continue
                icon_count = sum(state is True for state in found_states)
                absent_count = len(found_states) - icon_count
                if max(icon_count, absent_count) < 2:
                    tile["icon_disagreement"] = True
                    continue
                icon_present = icon_count > absent_count
                tile[state_key] = not icon_present
                score_key = "mic_icon_score" if state_key == "mic_on" else "camera_icon_score"
                scores = [
                    float(item[score_key])
                    for item in neighbors
                    if item[score_key] is not None
                ]
                mean_score = float(np.mean(scores)) if scores else 0.0
                quality = mean_score if icon_present else 1.0 - mean_score
                agreement = max(icon_count, absent_count) / len(found_states)
                tile[agreement_key] = agreement
                tile[samples_key] = len(found_states)
                tile[confidence_key] = max(0.0, min(quality, agreement))
                if len(set(found_states)) > 1:
                    tile["icon_disagreement"] = True


def detect_highlight_border(
    frame: np.ndarray,
    tile: dict[str, int],
) -> bool:
    x1, y1, x2, y2 = (
        tile["x1"],
        tile["y1"],
        tile["x2"],
        tile["y2"],
    )
    tile_image = frame[y1:y2, x1:x2]
    if tile_image.size == 0:
        return False

    height, width = tile_image.shape[:2]
    border = max(2, round(min(height, width) * 0.015))
    edge = np.zeros((height, width), dtype=np.uint8)
    edge[:border, :] = 1
    edge[-border:, :] = 1
    edge[:, :border] = 1
    edge[:, -border:] = 1
    hsv = cv2.cvtColor(tile_image, cv2.COLOR_BGR2HSV)
    highlighted = (
        (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 130)
        & (edge == 1)
    )
    edge_pixels = int(edge.sum())
    return edge_pixels > 0 and int(highlighted.sum()) / edge_pixels >= 0.08


def _ocr_name_and_box(
    ocr: Any,
    crop: np.ndarray,
) -> tuple[str | None, float, tuple[int, int, int, int] | None, str | None]:
    result = ocr.predict(input=crop)
    best = mapping.extract_best_name(mapping.result_to_text_scores(result))
    if best is None:
        return None, 0.0, None, None
    name, confidence = best

    payloads: list[dict[str, Any]] = []

    def collect_payloads(value: Any) -> None:
        if isinstance(value, (list, tuple)):
            for item in value:
                collect_payloads(item)
            return
        if hasattr(value, "json"):
            value = value.json
            if callable(value):
                value = value()
        if isinstance(value, dict):
            payload = value.get("res")
            payloads.append(payload if isinstance(payload, dict) else value)

    collect_payloads(result)
    target_key = _name_key(name)
    selected_text = name
    selected_box = None
    selected_score = -1.0
    for payload in payloads:
        texts = payload.get("rec_texts")
        if texts is None:
            texts = payload.get("texts")
        if texts is None:
            texts = []
        scores = payload.get("rec_scores")
        if scores is None:
            scores = payload.get("scores")
        if scores is None:
            scores = []
        boxes = None
        for key in ("rec_polys", "dt_polys", "rec_boxes", "boxes"):
            if payload.get(key) is not None:
                boxes = payload[key]
                break
        for index, text in enumerate(texts):
            raw_text = str(text)
            if _name_key(raw_text) != target_key:
                continue
            selected_text = raw_text
            if boxes is None or index >= len(boxes):
                continue
            score = float(scores[index]) if index < len(scores) else 0.0
            if score < selected_score:
                continue
            points = np.asarray(boxes[index], dtype=np.float32).reshape(-1, 2)
            selected_box = (
                int(np.floor(points[:, 0].min())),
                int(np.floor(points[:, 1].min())),
                int(np.ceil(points[:, 0].max())),
                int(np.ceil(points[:, 1].max())),
            )
            selected_score = score

    return name, float(confidence), selected_box, selected_text


def _read_tile_label(
    ocr: Any,
    frame: np.ndarray,
    tile: dict[str, int],
) -> tuple[str | None, float, tuple[int, int, int, int] | None, np.ndarray | None]:
    def preserve_truncation(result: tuple[str, float, tuple[int, int, int, int] | None, str | None]) -> str:
        raw_text = result[3] or result[0]
        return raw_text if _name_is_truncated(raw_text) else result[0]

    primary_crop = mapping.crop_participant_label(frame, tile)
    if primary_crop is None:
        return None, 0.0, None, None

    best = None
    try:
        best = _ocr_name_and_box(ocr, primary_crop)
    except Exception as exc:
        LOG.warning("Primary tile OCR failed: %s", exc)

    retry_needed = (
        best is None
        or best[0] is None
        or best[1] < OCR_RETRY_SCORE
        or _name_is_truncated(best[3] or "")
    )
    if not retry_needed:
        return preserve_truncation(best), best[1], best[2], primary_crop

    tile_image = frame[tile["y1"]:tile["y2"], tile["x1"]:tile["x2"]]
    if tile_image.size == 0:
        return None, 0.0, None, primary_crop
    height = tile_image.shape[0]
    label_region = tile_image[int(height * mapping.LABEL_CROP_START):, :]
    if label_region.size == 0:
        return None, 0.0, None, primary_crop
    retry_crop = cv2.resize(
        label_region,
        None,
        fx=2.5,
        fy=2.5,
        interpolation=cv2.INTER_CUBIC,
    )
    retry_crop = cv2.convertScaleAbs(retry_crop, alpha=1.15, beta=5)
    retry_crop = cv2.copyMakeBorder(
        retry_crop,
        8,
        8,
        8,
        8,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    try:
        retried = _ocr_name_and_box(ocr, retry_crop)
    except Exception as exc:
        LOG.warning("Enhanced tile OCR retry failed: %s", exc)
        retried = None

    if retried is not None and retried[0] is not None:
        if (
            best is None
            or best[0] is None
            or retried[1] > best[1]
            or (
                _name_is_truncated(best[3] or "")
                and not _name_is_truncated(retried[3] or "")
            )
        ):
            retry_box = retried[2]
            primary_box = None
            if retry_box is not None:
                primary_box = tuple(
                    int(round((coordinate - 8) * (3.0 / 2.5) + 24))
                    for coordinate in retry_box
                )
            return preserve_truncation(retried), retried[1], primary_box, retry_crop
    if best is not None and best[0] is not None:
        return preserve_truncation(best), best[1], best[2], primary_crop
    return None, 0.0, None, retry_crop


def _crop_tesseract_label(
    frame: np.ndarray,
    line: OCRLine,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    x1, y1, x2, y2 = line.box
    text_height = max(1, y2 - y1)
    left = max(0, x1 - 4)
    top = max(0, y1 - 4)
    right = min(frame.shape[1], x2 + max(40, round(text_height * 7)))
    bottom = min(frame.shape[0], y2 + 4)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError(f"Tesseract returned an invalid text box: {line.box}")
    text_box = (x1 - left, y1 - top, x2 - left, y2 - top)
    return crop, text_box


def _has_dark_label_backing(
    crop: np.ndarray,
    text_box: tuple[int, int, int, int],
) -> bool:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    top = max(0, text_box[1] - 2)
    bottom = min(gray.shape[0], text_box[3] + 3)
    band = gray[top:bottom, :]
    return (
        band.size > 0
        and float(band.mean()) <= 105
        and float(np.mean(band < 125)) >= 0.55
    )


def _trim_trailing_icon_words(line: OCRLine) -> OCRLine:
    word_count = len(line.word_texts)
    if (
        word_count < 3
        or len(line.word_boxes) != word_count
        or len(line.word_confidences) != word_count
    ):
        return line

    for split_index in range(2, word_count):
        previous_box = line.word_boxes[split_index - 1]
        next_box = line.word_boxes[split_index]
        previous_height = previous_box[3] - previous_box[1]
        gap = next_box[0] - previous_box[2]
        if gap < max(18, round(previous_height * 1.5)):
            continue

        name = " ".join(line.word_texts[:split_index])
        if not mapping.plausible_name(name):
            continue
        boxes = line.word_boxes[:split_index]
        confidences = line.word_confidences[:split_index]
        return OCRLine(
            text=name,
            confidence=float(np.mean(confidences)),
            box=(
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ),
            word_boxes=boxes,
            word_texts=line.word_texts[:split_index],
            word_confidences=confidences,
        )
    return line


def _trim_trailing_icon_words_with_template(
    frame: np.ndarray,
    line: OCRLine,
) -> OCRLine:
    trimmed = _trim_trailing_icon_words(line)
    if trimmed is not line:
        return trimmed

    word_count = len(line.word_texts)
    if (
        word_count < 3
        or len(line.word_boxes) != word_count
        or len(line.word_confidences) != word_count
    ):
        return line

    for split_index in range(2, word_count):
        name = " ".join(line.word_texts[:split_index])
        if not mapping.plausible_name(name):
            continue
        boxes = line.word_boxes[:split_index]
        confidences = line.word_confidences[:split_index]
        candidate = OCRLine(
            text=name,
            confidence=float(np.mean(confidences)),
            box=(
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ),
            word_boxes=boxes,
            word_texts=line.word_texts[:split_index],
            word_confidences=confidences,
        )
        crop, text_box = _crop_tesseract_label(frame, candidate)
        _, _, mic_score, camera_score = classify_icon_slots(
            crop,
            text_box,
            validated=True,
        )
        if max(float(mic_score or 0.0), float(camera_score or 0.0)) >= (
            ICON_MATCH_THRESHOLD
        ):
            return candidate
    return line


def _infer_label_tile_boxes(
    participants: list[dict[str, Any]],
    frame_shape: tuple[int, ...],
) -> None:
    if not participants:
        return

    frame_height, frame_width = frame_shape[:2]
    x_tolerance = max(12, round(frame_width * 0.02))
    columns: list[list[int]] = []
    anchors: list[float] = []
    for index in sorted(
        range(len(participants)),
        key=lambda item: participants[item]["line"].box[0],
    ):
        left = participants[index]["line"].box[0]
        column_index = next(
            (
                column
                for column, anchor in enumerate(anchors)
                if abs(left - anchor) <= x_tolerance
            ),
            None,
        )
        if column_index is None:
            columns.append([index])
            anchors.append(float(left))
        else:
            columns[column_index].append(index)
            anchors[column_index] = float(np.median([
                participants[item]["line"].box[0]
                for item in columns[column_index]
            ]))

    column_order = sorted(range(len(columns)), key=lambda column: anchors[column])
    padding = max(4, round(frame_width * 0.004))
    bounds: dict[int, tuple[int, int]] = {}
    for order, column_index in enumerate(column_order):
        left = max(0, round(anchors[column_index]) - padding)
        if order + 1 < len(column_order):
            next_anchor = round(anchors[column_order[order + 1]])
            right = max(left + 1, next_anchor - padding)
        else:
            right = frame_width
        bounds[column_index] = (left, right)

    column_widths = [
        right - left
        for left, right in bounds.values()
        if right > left
    ]
    base_column_width = float(np.median(column_widths)) if column_widths else frame_width
    repeated_row_gaps = []
    for column in columns:
        y_positions = sorted(
            participants[index]["line"].box[1]
            for index in column
        )
        repeated_row_gaps.extend(
            gap
            for gap in np.diff(y_positions)
            if frame_height * 0.1 <= gap <= frame_height * 0.9
        )
    base_row_height = (
        float(np.median(repeated_row_gaps))
        if repeated_row_gaps
        else None
    )

    for column_index, column in enumerate(columns):
        left, right = bounds[column_index]
        column_width = max(1, right - left)
        y_positions = sorted(
            (
                participants[index]["line"].box[1],
                index,
            )
            for index in column
        )
        local_gaps = [
            next_y - current_y
            for (current_y, _), (next_y, _) in zip(
                y_positions,
                y_positions[1:],
            )
            if frame_height * 0.1 <= next_y - current_y <= frame_height * 0.9
        ]
        if local_gaps:
            tile_height = int(round(float(np.median(local_gaps))))
        elif base_row_height is not None:
            span = max(1, round(column_width / max(base_column_width, 1.0)))
            tile_height = int(round(base_row_height * span))
        elif len(columns) > 1:
            tile_height = int(round(column_width * 0.75))
        else:
            tile_height = frame_height
        tile_height = min(frame_height, max(1, tile_height))

        for _, index in y_positions:
            line = participants[index]["line"]
            text_height = max(1, line.box[3] - line.box[1])
            bottom = min(
                frame_height,
                line.box[3] + max(8, round(text_height * 0.9)),
            )
            top = max(0, bottom - tile_height)
            participants[index]["tile"] = {
                "x1": left,
                "y1": top,
                "x2": right,
                "y2": bottom,
                "width": right - left,
                "height": bottom - top,
            }


def _filter_shared_screen_lines(
    frame: np.ndarray,
    lines: list[OCRLine],
) -> list[OCRLine]:
    tiles = mapping.detect_tiles(frame)
    if not tiles or not lines:
        return lines

    assigned_lines: list[tuple[OCRLine, int | None]] = []
    counts = [0] * len(tiles)
    for line in lines:
        x1, y1, x2, y2 = line.box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        tile_index = next(
            (
                index
                for index, tile in enumerate(tiles)
                if tile["x1"] <= center_x < tile["x2"]
                and tile["y1"] <= center_y < tile["y2"]
            ),
            None,
        )
        assigned_lines.append((line, tile_index))
        if tile_index is not None:
            counts[tile_index] += 1

    populated_counts = [count for count in counts if count > 0]
    if not populated_counts:
        return lines
    dense_threshold = max(
        DENSE_SCREEN_TILE_MIN_LINES,
        min(populated_counts) * DENSE_SCREEN_TILE_LINE_MULTIPLIER,
    )
    dense_tiles = {
        index
        for index, count in enumerate(counts)
        if count >= dense_threshold
    }
    if not dense_tiles:
        return lines

    return [
        line
        for line, tile_index in assigned_lines
        if tile_index is not None and tile_index not in dense_tiles
    ]


def _read_tesseract_participants(
    frame: np.ndarray,
    ocr: TesseractFrameOCR,
) -> list[dict[str, Any]]:
    participants = []
    lines = _filter_shared_screen_lines(frame, ocr.read_lines(frame))
    for detected_line in lines:
        line = _trim_trailing_icon_words_with_template(frame, detected_line)
        x1, y1, x2, y2 = line.box
        if y2 - y1 > frame.shape[0] * 0.08:
            continue
        crop, text_box = _crop_tesseract_label(frame, line)
        mic_found, camera_found, mic_score, camera_score = classify_icon_slots(
            crop,
            text_box,
            validated=True,
        )
        icon_evidence = (
            float(mic_score or 0.0) >= ICON_MATCH_THRESHOLD
            or float(camera_score or 0.0) >= ICON_MATCH_THRESHOLD
        )
        normalized_name = mapping.normalize_text(line.text)
        words = normalized_name.split()
        full_name_read = (
            mapping.plausible_name(normalized_name)
            and line.confidence >= mapping.MIN_OCR_SCORE
            and (
                not line.word_confidences
                or all(
                    score >= MIN_TESSERACT_WORD_SCORE
                    for score in line.word_confidences
                )
            )
            and _has_dark_label_backing(crop, text_box)
        )
        weak_name_candidate = (
            len(words) >= 2
            and mapping.plausible_name(normalized_name)
            and line.confidence >= mapping.MIN_OCR_SCORE
            and _has_dark_label_backing(crop, text_box)
        )
        single_name_read = (
            len(words) == 1
            and len(words[0]) >= 2
            and line.confidence >= 0.85
            and icon_evidence
        )
        if (
            not icon_evidence
            and not full_name_read
            and not single_name_read
            and line.word_boxes
        ):
            first_word = OCRLine(
                text=line.text,
                confidence=line.confidence,
                box=line.word_boxes[0],
            )
            word_crop, word_text_box = _crop_tesseract_label(frame, first_word)
            word_icon_result = classify_icon_slots(
                word_crop,
                word_text_box,
                validated=True,
            )
            if (
                float(word_icon_result[2] or 0.0) >= ICON_MATCH_THRESHOLD
                or float(word_icon_result[3] or 0.0) >= ICON_MATCH_THRESHOLD
            ):
                crop, text_box = word_crop, word_text_box
                mic_found, camera_found, mic_score, camera_score = word_icon_result
                icon_evidence = True
        if not (
            full_name_read
            or single_name_read
            or weak_name_candidate
            or icon_evidence
        ):
            continue

        raw_name = (
            normalized_name
            if full_name_read or single_name_read
            else None
        )
        participants.append({
            "line": line,
            "name": raw_name,
            "confidence": line.confidence if raw_name is not None else 0.0,
            "label_crop": crop,
            "text_box": text_box,
            "mic_icon_found": mic_found,
            "camera_icon_found": camera_found,
            "mic_icon_score": mic_score,
            "camera_icon_score": camera_score,
        })

    _infer_label_tile_boxes(participants, frame.shape)
    return participants


def _assign_positions(
    tiles: list[dict[str, int]],
    frame_height: int,
) -> list[tuple[int, int]]:
    tolerance = max(8, round(frame_height * 0.01))
    ordered = sorted(
        range(len(tiles)),
        key=lambda index: (tiles[index]["y1"], tiles[index]["x1"]),
    )
    rows: list[list[int]] = []
    row_y = []
    for index in ordered:
        tile_y = tiles[index]["y1"]
        row_index = next(
            (
                row
                for row, anchor in enumerate(row_y)
                if abs(tile_y - anchor) <= tolerance
            ),
            None,
        )
        if row_index is None:
            row_index = len(rows)
            rows.append([])
            row_y.append(tile_y)
        rows[row_index].append(index)

    positions: list[tuple[int, int]] = [(0, 0)] * len(tiles)
    for row_index, row in enumerate(rows):
        for column_index, tile_index in enumerate(
            sorted(row, key=lambda index: tiles[index]["x1"])
        ):
            positions[tile_index] = (row_index, column_index)
    return positions


def _smooth_mic_states(samples: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[int, str, str | None], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        for tile in sample["tiles"]:
            layout = tile["layout_id"] if tile["name_unresolved"] else None
            grouped[(sample["window_index"], tile["name"], layout)].append(tile)

    for records in grouped.values():
        records.sort(key=lambda item: item["timestamp"])
        for index, tile in enumerate(records):
            neighbors = records[max(0, index - 1):index + 2]
            for state_key, smoothed_key in (
                ("mic_on", "smoothed_mic_on"),
                ("camera_on", "smoothed_camera_on"),
            ):
                states = [
                    item.get(state_key)
                    for item in neighbors
                    if item.get(state_key) is not None
                ]
                on_count = sum(state is True for state in states)
                off_count = sum(state is False for state in states)
                if on_count > off_count:
                    tile[smoothed_key] = True
                elif off_count > on_count:
                    tile[smoothed_key] = False
                else:
                    tile[smoothed_key] = tile.get(state_key)


def process_video(
    video_path: Path,
    diarization_path: Path,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    fps: float = DEFAULT_FPS,
    max_windows: int | None = None,
    padding_seconds: float = TALKNET_PADDING_SECONDS,
    merge_gap_seconds: float = TALKNET_MERGE_GAP_SECONDS,
    diagnostics_dir: Path = DIAGNOSTICS_DIR,
    ocr_engine: Any = None,
) -> dict[str, Any]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if not diarization_path.is_file():
        raise FileNotFoundError(f"Diarization JSON not found: {diarization_path}")
    if fps <= 0:
        raise ValueError("Sampling FPS must be positive.")
    if max_windows is not None and max_windows < 1:
        raise ValueError("--max-windows must be at least one.")

    diarization = json.loads(diarization_path.read_text(encoding="utf-8"))
    use_tesseract = ocr_engine is None or isinstance(
        ocr_engine,
        TesseractFrameOCR,
    )
    if ocr_engine is None:
        ocr_engine = TesseractFrameOCR()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")

    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if source_fps <= 0 or frame_count <= 1:
            raise RuntimeError("Could not determine source video duration.")
        duration_seconds = (frame_count - 1) / source_fps
        declared_duration = diarization.get("duration_seconds")
        if declared_duration is not None:
            declared_duration = float(declared_duration)
            if not math.isfinite(declared_duration) or declared_duration <= 0:
                raise ValueError("Diarization duration_seconds must be positive.")
            duration_seconds = min(duration_seconds, declared_duration)

        analysis_interval = diarization.get("analysis_interval")
        analysis_start = 0.0
        if analysis_interval is not None:
            if not isinstance(analysis_interval, dict):
                raise ValueError("Diarization analysis_interval must be an object.")
            analysis_start = float(analysis_interval.get("start_seconds", 0.0))
            interval_end = analysis_interval.get("end_seconds")
            if not math.isfinite(analysis_start) or analysis_start < 0:
                raise ValueError("Analysis interval start must be non-negative.")
            if interval_end is not None:
                interval_end = float(interval_end)
                if not math.isfinite(interval_end) or interval_end <= 0:
                    raise ValueError("Analysis interval end must be positive.")
                duration_seconds = min(duration_seconds, interval_end)
        if analysis_start >= duration_seconds:
            raise ValueError("Analysis interval does not overlap the source video.")

        windows = build_speech_windows(
            diarization,
            duration_seconds,
            padding_seconds=padding_seconds,
            merge_gap_seconds=merge_gap_seconds,
        )
        bounded_windows = []
        for window in windows:
            start = max(float(window["start_seconds"]), analysis_start)
            end = min(float(window["end_seconds"]), duration_seconds)
            if end <= start:
                continue
            bounded_windows.append({
                **window,
                "start_seconds": start,
                "end_seconds": end,
                "start_timestamp": format_timestamp(start),
                "end_timestamp": format_timestamp(end),
            })
        windows = bounded_windows
        if max_windows is not None:
            windows = windows[:max_windows]

        samples: list[dict[str, Any]] = []
        low_confidence_dir = diagnostics_dir / "low_confidence"
        sample_step = 1.0 / fps
        processed_samples = 0
        for window_index, window in enumerate(windows):
            start = float(window["start_seconds"])
            end = float(window["end_seconds"])
            timestamp = start
            previous_frame = None
            previous_signature = None
            previous_crops: dict[tuple[int, int], tuple[dict[str, int], np.ndarray]] = {}
            name_cache: dict[
                tuple[tuple[Any, ...], tuple[int, int]],
                tuple[str | None, float, tuple[int, int, int, int] | None],
            ] = {}
            last_ocr_timestamp: float | None = None

            while timestamp < end - 1e-9:
                if not capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000):
                    raise RuntimeError(f"Could not seek to {timestamp:.3f}s.")
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(
                        f"Could not read a frame inside speech window "
                        f"{window_index} at {timestamp:.3f}s."
                    )

                participants = (
                    _read_tesseract_participants(frame, ocr_engine)
                    if use_tesseract
                    else []
                )
                if participants:
                    tiles = [participant["tile"] for participant in participants]
                    tiles_detected = True
                else:
                    tiles = mapping.detect_tiles(frame)
                    tiles_detected = bool(tiles) and not use_tesseract
                if not tiles:
                    frame_height, frame_width = frame.shape[:2]
                    tiles = [{
                        "x1": 0,
                        "y1": 0,
                        "x2": frame_width,
                        "y2": frame_height,
                        "width": frame_width,
                        "height": frame_height,
                    }]
                positions = _assign_positions(tiles, frame.shape[0])
                signature = (
                    frame.shape[1],
                    frame.shape[0],
                    *tuple(
                        tuple(round(tile[key] / 8) for key in ("x1", "y1", "x2", "y2"))
                        for tile in tiles
                    ),
                )
                frame_change = 0.0
                if previous_frame is not None:
                    previous_small = cv2.resize(
                        cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY),
                        (32, 18),
                        interpolation=cv2.INTER_AREA,
                    )
                    current_small = cv2.resize(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                        (32, 18),
                        interpolation=cv2.INTER_AREA,
                    )
                    frame_change = float(
                        cv2.absdiff(previous_small, current_small).mean()
                    )
                reread_names = (
                    previous_frame is None
                    or signature != previous_signature
                    or frame_change >= LARGE_FRAME_CHANGE_THRESHOLD
                    or last_ocr_timestamp is None
                    or timestamp - last_ocr_timestamp >= NAME_REFRESH_SECONDS
                    or use_tesseract
                )
                current_crops: dict[
                    tuple[int, int],
                    tuple[dict[str, int], np.ndarray],
                ] = {}
                sample = {
                    "window_index": window_index,
                    "timestamp": timestamp,
                    "window_end": end,
                    "layout_signature": signature,
                    "tiles": [],
                }

                bottom_tile_edge = max(tile["y2"] for tile in tiles)
                for tile_index, tile in enumerate(tiles):
                    position = positions[tile_index]
                    crop_tile = dict(tile)
                    bottom_gap = frame.shape[0] - tile["y2"]
                    if (
                        tile["y2"] == bottom_tile_edge
                        and 0 < bottom_gap <= frame.shape[0] * 0.05
                    ):
                        crop_tile["y2"] = frame.shape[0]
                        crop_tile["height"] = frame.shape[0] - tile["y1"]

                    participant = (
                        participants[tile_index]
                        if use_tesseract and participants
                        else None
                    )
                    if participant is not None:
                        label_crop = participant["label_crop"]
                        name = participant["name"]
                        name_confidence = participant["confidence"]
                        text_box = participant["text_box"]
                        used_crop = label_crop
                    elif use_tesseract:
                        label_crop = mapping.crop_participant_label(
                            frame,
                            crop_tile,
                        )
                        name = None
                        name_confidence = 0.0
                        text_box = None
                        used_crop = label_crop
                    else:
                        label_crop = mapping.crop_participant_label(
                            frame,
                            crop_tile,
                        )
                    cache_key = (signature, position)
                    if not use_tesseract:
                        if reread_names:
                            if label_crop is None:
                                name, name_confidence, text_box, used_crop = (
                                    None,
                                    0.0,
                                    None,
                                    None,
                                )
                            else:
                                name, name_confidence, text_box, used_crop = _read_tile_label(
                                    ocr_engine,
                                    frame,
                                    crop_tile,
                                )
                            name_cache[cache_key] = (
                                name,
                                name_confidence,
                                text_box,
                            )
                        else:
                            name, name_confidence, text_box = name_cache.get(
                                cache_key,
                                (None, 0.0, None),
                            )
                            used_crop = label_crop

                    if use_tesseract:
                        validated = (
                            participant is not None
                            and _is_tile_strip_inside_frame(frame, crop_tile)
                            and label_crop is not None
                            and text_box is not None
                        )
                    else:
                        validated = (
                            tiles_detected
                            and _is_tile_strip_inside_frame(frame, crop_tile)
                            and label_crop is not None
                            and (
                                text_box is not None
                                or _has_name_strip(label_crop)
                            )
                        )
                    mic_icon_found, camera_icon_found, mic_icon_score, camera_icon_score = (
                        classify_icon_slots(
                            label_crop,
                            text_box,
                            validated=validated,
                        )
                    )
                    previous_tile = previous_crops.get(position)
                    motion_score = None
                    if (
                        previous_signature == signature
                        and previous_tile is not None
                        and previous_tile[0] == tile
                        and previous_tile[1].shape == frame[
                            tile["y1"]:tile["y2"],
                            tile["x1"]:tile["x2"],
                        ].shape
                    ):
                        current_tile_crop = frame[
                            tile["y1"]:tile["y2"],
                            tile["x1"]:tile["x2"],
                        ]
                        motion_score = float(
                            cv2.absdiff(previous_tile[1], current_tile_crop).mean()
                        )
                    current_tile_crop = frame[
                        tile["y1"]:tile["y2"],
                        tile["x1"]:tile["x2"],
                    ].copy()
                    current_crops[position] = (dict(tile), current_tile_crop)
                    tile_observation = {
                        "timestamp": timestamp,
                        "position": position,
                        "box": {
                            key: int(tile[key])
                            for key in ("x1", "y1", "x2", "y2")
                        },
                        "raw_name": name,
                        "name": None,
                        "name_unresolved": False,
                        "ocr_confidence": float(name_confidence),
                        "mic_icon_found": mic_icon_found,
                        "camera_icon_found": camera_icon_found,
                        "mic_icon_score": mic_icon_score,
                        "camera_icon_score": camera_icon_score,
                        "mic_on": None,
                        "camera_on": None,
                        "mic_confidence": 0.0,
                        "camera_confidence": 0.0,
                        "validated": validated,
                        "icon_disagreement": False,
                        "motion_sample": motion_score,
                        "motion_score": None,
                        "tile_area": int(tile["width"] * tile["height"]),
                        "highlight_border": detect_highlight_border(frame, tile),
                        "layout_id": repr(signature),
                        "diagnostic_crop": used_crop,
                    }
                    sample["tiles"].append(tile_observation)

                samples.append(sample)
                processed_samples += 1
                if use_tesseract and processed_samples % 20 == 0:
                    LOG.info(
                        "Processed %d speech samples through Tesseract.",
                        processed_samples,
                    )
                if reread_names:
                    last_ocr_timestamp = timestamp
                previous_frame = frame
                previous_signature = signature
                previous_crops = current_crops
                timestamp += sample_step

        resolve_names(samples)
        _verify_icon_states(samples, sample_step)
        _smooth_mic_states(samples)

        for sample in samples:
            for tile in sample["tiles"]:
                tile["motion_camera_on"] = None
                if tile["motion_sample"] is not None:
                    tile["motion_camera_on"] = (
                        tile["motion_sample"] >= CAMERA_MOTION_THRESHOLD
                    )

        motion_by_tile: dict[tuple[int, str, str | None], list[float]] = defaultdict(list)
        for sample in samples:
            for tile in sample["tiles"]:
                if tile["motion_sample"] is not None:
                    layout = tile["layout_id"] if tile["name_unresolved"] else None
                    motion_by_tile[
                        (sample["window_index"], tile["name"], layout)
                    ].append(float(tile["motion_sample"]))
        for sample in samples:
            for tile in sample["tiles"]:
                layout = tile["layout_id"] if tile["name_unresolved"] else None
                scores = motion_by_tile.get(
                    (sample["window_index"], tile["name"], layout),
                    [],
                )
                if scores:
                    tile["motion_score"] = float(np.mean(scores))
                    tile["motion_camera_on"] = (
                        tile["motion_score"] >= CAMERA_MOTION_THRESHOLD
                    )
                tile["camera_state_conflict"] = (
                    tile["smoothed_camera_on"] is not None
                    and tile["motion_camera_on"] is not None
                    and tile["smoothed_camera_on"] != tile["motion_camera_on"]
                )
                if tile["diagnostic_crop"] is not None and (
                    tile["name_unresolved"]
                    or tile["ocr_confidence"] < LOW_CONFIDENCE_THRESHOLD
                    or not tile["validated"]
                    or tile["mic_on"] is None
                    or tile["camera_on"] is None
                    or tile["icon_disagreement"]
                    or tile["mic_confidence"] < LOW_CONFIDENCE_THRESHOLD
                    or tile["camera_confidence"] < LOW_CONFIDENCE_THRESHOLD
                    or tile["camera_state_conflict"]
                ):
                    low_confidence_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = low_confidence_dir / (
                        f"w{sample['window_index']:03d}_"
                        f"t{sample['timestamp']:010.3f}_"
                        f"r{tile['position'][0]}_c{tile['position'][1]}.jpg"
                    )
                    if not cv2.imwrite(str(crop_path), tile["diagnostic_crop"]):
                        raise RuntimeError(
                            f"Could not save low-confidence crop: {crop_path}"
                        )

        timeline: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sample in samples:
            tile_end = min(
                float(sample["window_end"]),
                float(sample["timestamp"]) + sample_step,
            )
            for tile in sample["tiles"]:
                record = {
                    "start": round(float(sample["timestamp"]), 3),
                    "end": round(tile_end, 3),
                    "start_time": format_timestamp(float(sample["timestamp"])),
                    "end_time": format_timestamp(tile_end),
                    "mic_on": tile["smoothed_mic_on"],
                    "camera_on": tile["smoothed_camera_on"],
                    "mic_icon_agreement": round(
                        tile["mic_icon_agreement"],
                        3,
                    ),
                    "camera_icon_agreement": round(
                        tile["camera_icon_agreement"],
                        3,
                    ),
                    "mic_icon_samples": tile["mic_icon_samples"],
                    "camera_icon_samples": tile["camera_icon_samples"],
                    "mic_icon_score": (
                        round(tile["mic_icon_score"], 4)
                        if tile["mic_icon_score"] is not None
                        else None
                    ),
                    "camera_confidence": round(
                        tile["camera_confidence"],
                        3,
                    ),
                    "camera_icon_score": (
                        round(tile["camera_icon_score"], 4)
                        if tile["camera_icon_score"] is not None
                        else None
                    ),
                    "motion_score": (
                        round(tile["motion_score"], 6)
                        if tile["motion_score"] is not None
                        else None
                    ),
                    "motion_camera_on": tile["motion_camera_on"],
                    "camera_state_conflict": tile["camera_state_conflict"],
                    "validated": tile["validated"],
                    "tile_area": tile["tile_area"],
                    "highlight_border": tile["highlight_border"],
                    "confidence": round(tile["mic_confidence"], 3),
                    "name_unresolved": tile["name_unresolved"],
                    "window_index": sample["window_index"],
                    "layout_id": tile["layout_id"],
                }
                intervals = timeline[tile["name"]]
                if intervals:
                    previous = intervals[-1]
                    same_state = all(
                        previous[key] == record[key]
                        for key in (
                            "mic_on",
                            "camera_on",
                            "camera_state_conflict",
                            "validated",
                            "highlight_border",
                            "name_unresolved",
                            "window_index",
                            "layout_id",
                        )
                    )
                    if (
                        same_state
                        and abs(previous["end"] - record["start"]) < 1e-6
                    ):
                        previous_count = previous.get("_samples", 1)
                        previous["end"] = record["end"]
                        previous["end_time"] = record["end_time"]
                        previous["tile_area"] = round(
                            (
                                previous["tile_area"] * previous_count
                                + record["tile_area"]
                            )
                            / (previous_count + 1)
                        )
                        previous["confidence"] = round(
                            (
                                previous["confidence"] * previous_count
                                + record["confidence"]
                            )
                            / (previous_count + 1),
                            3,
                        )
                        previous["camera_confidence"] = round(
                            (
                                previous["camera_confidence"] * previous_count
                                + record["camera_confidence"]
                            )
                            / (previous_count + 1),
                            3,
                        )
                        for score_key in ("mic_icon_score", "camera_icon_score"):
                            previous_score = previous[score_key]
                            current_score = record[score_key]
                            if current_score is not None:
                                if previous_score is None:
                                    previous[score_key] = current_score
                                else:
                                    previous[score_key] = round(
                                        (
                                            previous_score * previous_count
                                            + current_score
                                        )
                                        / (previous_count + 1),
                                        4,
                                    )
                        for agreement_key in (
                            "mic_icon_agreement",
                            "camera_icon_agreement",
                        ):
                            previous[agreement_key] = min(
                                previous[agreement_key],
                                record[agreement_key],
                            )
                        for samples_key in (
                            "mic_icon_samples",
                            "camera_icon_samples",
                        ):
                            previous[samples_key] = min(
                                previous[samples_key],
                                record[samples_key],
                            )
                        previous["_samples"] = previous_count + 1
                        continue
                record["_samples"] = 1
                intervals.append(record)

        output = {
            "video": str(video_path),
            "diarization": str(diarization_path),
            "sampling_fps": fps,
            "padding_seconds": padding_seconds,
            "merge_gap_seconds": merge_gap_seconds,
            "camera_motion_threshold": CAMERA_MOTION_THRESHOLD,
            "speech_windows": windows,
            "tiles": {
                name: [
                    {key: value for key, value in interval.items() if key != "_samples"}
                    for interval in intervals
                ]
                for name, intervals in timeline.items()
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            temporary_path.write_text(
                json.dumps(output, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary_path, output_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return output
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract participant microphone and camera state features."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--diarization-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument(
        "--padding-seconds",
        type=float,
        default=TALKNET_PADDING_SECONDS,
    )
    parser.add_argument(
        "--merge-gap-seconds",
        type=float,
        default=TALKNET_MERGE_GAP_SECONDS,
    )
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive.")
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be at least one.")
    result = process_video(
        args.video,
        args.diarization_json,
        output_path=args.output_json,
        fps=args.fps,
        max_windows=args.max_windows,
        padding_seconds=args.padding_seconds,
        merge_gap_seconds=args.merge_gap_seconds,
    )
    print(
        f"Processed {len(result['speech_windows'])} speech windows; "
        f"wrote {len(result['tiles'])} tile timelines to {args.output_json}."
    )
