from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any


def _tesseract_executable() -> Path | None:
    configured = os.getenv("ZOHOMEETINGIQ_TESSERACT_CMD")
    if configured:
        candidate = Path(configured).expanduser()
        return candidate if candidate.is_file() else None

    found = shutil.which("tesseract")
    if found:
        return Path(found)
    if os.name == "nt":
        candidates = (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        )
        return next((candidate for candidate in candidates if candidate.is_file()), None)
    return None


class ParticipantOCR:
    """Read displayed platform labels; OCR output is never a speaker proof."""

    _UPSCALE_FACTOR = 1.5
    _UPSCALE_MAX_DIMENSION = 1920

    def __init__(self, language: str = "eng", minimum_confidence: float = 45.0) -> None:
        import cv2
        import pytesseract

        executable = _tesseract_executable()
        if executable is None:
            raise FileNotFoundError(
                "Tesseract executable was not found. Set ZOHOMEETINGIQ_TESSERACT_CMD "
                "or install Tesseract 5 with English trained data."
            )
        pytesseract.pytesseract.tesseract_cmd = str(executable)
        languages = pytesseract.get_languages(config="")
        if language not in languages:
            raise RuntimeError(
                f"Tesseract language data '{language}' is unavailable. "
                f"Installed languages: {languages}"
            )
        self._pytesseract = pytesseract
        self._cv2 = cv2
        self.language = language
        self.minimum_confidence = float(minimum_confidence)
        self.device = "cpu"

    def read_labels(
        self,
        frame: Any,
        timestamp: float,
        layout_type: str = "unknown",
    ) -> list[dict[str, Any]]:
        scale = (
            self._UPSCALE_FACTOR
            if max(frame.shape[:2]) <= self._UPSCALE_MAX_DIMENSION
            else 1.0
        )
        ocr_frame = (
            self._cv2.resize(
                frame,
                None,
                fx=scale,
                fy=scale,
                interpolation=self._cv2.INTER_CUBIC,
            )
            if scale != 1.0
            else frame
        )
        data = self._pytesseract.image_to_data(
            ocr_frame,
            lang=self.language,
            config="--psm 11",
            output_type=self._pytesseract.Output.DICT,
        )
        grouped: dict[tuple[int, int, int, int], list[dict[str, Any]]] = {}
        for index, raw_text in enumerate(data.get("text", [])):
            text = re.sub(r"\s+", " ", str(raw_text)).strip()
            try:
                confidence = float(data["conf"][index])
                x = round(int(data["left"][index]) / scale)
                y = round(int(data["top"][index]) / scale)
                width = round(int(data["width"][index]) / scale)
                height = round(int(data["height"][index]) / scale)
                line_key = tuple(
                    int(data[key][index])
                    for key in ("page_num", "block_num", "par_num", "line_num")
                )
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if (
                not text
                or confidence < self.minimum_confidence
                or width <= 0
                or height <= 0
                or not any(character.isalpha() for character in text)
            ):
                continue
            grouped.setdefault(line_key, []).append({
                "text": text,
                "confidence": confidence,
                "bbox": [x, y, width, height],
            })

        observations = []
        for tokens in grouped.values():
            text = " ".join(token["text"] for token in tokens).strip()
            if not text:
                continue
            left = min(token["bbox"][0] for token in tokens)
            top = min(token["bbox"][1] for token in tokens)
            right = max(token["bbox"][0] + token["bbox"][2] for token in tokens)
            bottom = max(token["bbox"][1] + token["bbox"][3] for token in tokens)
            observations.append({
                "candidate_name": text,
                "ocr_confidence": sum(t["confidence"] for t in tokens) / len(tokens),
                "bbox": [left, top, right - left, bottom - top],
                "timestamp": float(timestamp),
                "layout_type": layout_type,
                "evidence_source": "video_ocr",
            })
        return observations

    def read_name_strips(
        self,
        frame: Any,
        timestamp: float,
        borders: list[list[int]],
    ) -> list[dict[str, Any]]:
        """OCR only the lower name strip of stable active-video tiles."""
        observations = []
        seen: set[tuple[int, int, int, int]] = set()
        for border in borders:
            if len(border) != 4:
                continue
            x, y, width, height = (int(value) for value in border)
            strip = frame[
                max(0, y + int(height * 0.58)):min(frame.shape[0], y + height),
                max(0, x):min(frame.shape[1], x + width),
            ]
            if strip.size == 0:
                continue
            scale = (
                self._UPSCALE_FACTOR
                if max(strip.shape[:2]) <= self._UPSCALE_MAX_DIMENSION
                else 1.0
            )
            scaled = (
                self._cv2.resize(
                    strip,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=self._cv2.INTER_CUBIC,
                )
                if scale != 1.0
                else strip
            )
            data = self._pytesseract.image_to_data(
                scaled,
                lang=self.language,
                config="--psm 11",
                output_type=self._pytesseract.Output.DICT,
            )
            words = []
            confidences = []
            positions = []
            for index, raw_text in enumerate(data.get("text", [])):
                text = re.sub(r"\s+", " ", str(raw_text)).strip()
                if not text:
                    continue
                try:
                    confidence = float(data["conf"][index])
                    word_x = round(int(data["left"][index]) / scale)
                    word_y = round(int(data["top"][index]) / scale)
                    word_width = round(int(data["width"][index]) / scale)
                    word_height = round(int(data["height"][index]) / scale)
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
                if (
                    confidence < self.minimum_confidence
                    or not any(character.isalpha() for character in text)
                ):
                    continue
                words.append(text)
                confidences.append(confidence)
                positions.append([
                    word_x,
                    word_y,
                    word_width,
                    word_height,
                ])
            if not words:
                continue
            name = " ".join(words).strip()
            left = min(position[0] for position in positions) + x
            top = min(position[1] for position in positions) + (
                y + int(height * 0.58)
            )
            right = max(
                position[0] + position[2]
                for position in positions
            ) + x
            bottom = max(
                position[1] + position[3]
                for position in positions
            ) + y + int(height * 0.58)
            bbox = [
                left,
                top,
                right - left,
                bottom - top,
            ]
            key = (
                left,
                top,
                right - left,
                bottom - top,
            )
            if key in seen:
                continue
            seen.add(key)
            observations.append({
                "candidate_name": name,
                "ocr_confidence": sum(confidences) / len(confidences),
                "bbox": bbox,
                "timestamp": float(timestamp),
                "layout_type": "zoom_gallery",
                "evidence_source": "video_ocr_name_strip",
            })
        return observations


def associate_labels_to_faces(
    labels: list[dict[str, Any]],
    tracked_faces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Associate only a label geometrically below one unique face track."""
    associations = []
    for label in labels:
        lx, ly, lw, lh = label["bbox"]
        label_center_x = lx + lw / 2
        candidates = []
        for face in tracked_faces:
            x, y, width, height = face["bbox"]
            horizontal_overlap = max(
                0.0,
                min(lx + lw, x + width) - max(lx, x),
            )
            overlap_ratio = horizontal_overlap / max(1.0, min(lw, width))
            label_below_face = (
                ly + lh >= y + height * 0.35
                and ly <= y + height * 1.8
            )
            center_distance = abs(label_center_x - (x + width / 2))
            horizontal_near = center_distance <= max(width * 0.85, lw * 0.75)
            if overlap_ratio >= 0.2 and label_below_face and horizontal_near:
                candidates.append((center_distance, face))

        if len(candidates) != 1:
            associations.append({
                **label,
                "track_id": None,
                "association_status": "AMBIGUOUS" if candidates else "UNASSOCIATED",
            })
            continue

        associations.append({
            **label,
            "track_id": candidates[0][1]["track_id"],
            "association_status": "SPATIAL_CANDIDATE",
        })
    return associations


def stable_label_tile_ids(
    label_observations: list[dict[str, Any]],
) -> dict[str, str]:
    """Use repeated, non-duplicated display labels to bridge short visual tracks."""
    observations_by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in label_observations:
        if (
            item.get("association_status") == "SPATIAL_CANDIDATE"
            and item.get("track_id")
            and item.get("candidate_name")
        ):
            key = " ".join(str(item["candidate_name"]).casefold().split())
            observations_by_label[key].append(item)

    aliases = {}
    for normalized_label, observations in observations_by_label.items():
        if len(observations) < 2:
            continue
        duplicate_at_time = set()
        tracks_by_timestamp: dict[float, set[str]] = defaultdict(set)
        for item in observations:
            track_id = item.get("participant_tile_id") or item.get("track_id")
            if not track_id:
                continue
            tracks_by_timestamp[round(float(item["timestamp"]), 3)].add(
                str(track_id)
            )
        for tracks in tracks_by_timestamp.values():
            if len(tracks) > 1:
                duplicate_at_time.update(tracks)

        track_ids = {
            str(item.get("participant_tile_id") or item.get("track_id"))
            for item in observations
            if item.get("participant_tile_id") or item.get("track_id")
        }
        if track_ids.intersection(duplicate_at_time):
            continue
        tile_id = "DISPLAY_TILE_" + sha256(
            normalized_label.encode("utf-8")
        ).hexdigest()[:12]
        for track_id in track_ids:
            aliases[track_id] = tile_id

    return aliases
