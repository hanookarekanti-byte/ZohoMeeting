from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DIARIZATION_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = DIARIZATION_DIR / "webcam_off_run"
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from diarization.merge_named_diarization import infer_speaker_names
from diarization.mic_state_detector import ICON_MATCH_THRESHOLD, process_video
from diarization.time_format import format_timestamp
from diarization.voice_identity import (
    DEFAULT_MATCH_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_PROFILE_PATH,
    DEFAULT_VOICE_MODEL,
    VoiceProfileStore,
    compute_speaker_embeddings,
)

MIC_EVIDENCE_MIN_CONFIDENCE = 0.7


def _is_truncated_name(name: str) -> bool:
    return name.rstrip().endswith(("...", "…", "..", "-"))


def _number(value: Any, description: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a number.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{description} must be finite.")
    return result


def _integer(value: Any, description: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{description} must be an integer.")
    number = _number(value, description)
    integer = int(number)
    if integer != number:
        raise ValueError(f"{description} must be an integer.")
    return integer


def normalize_transcript(transcript: dict[str, Any]) -> dict[str, Any]:
    source_turns = transcript.get("conversation")
    if source_turns is None:
        source_turns = transcript.get("turns")
    if not isinstance(source_turns, list) or not source_turns:
        raise ValueError("Transcript must contain a non-empty conversation or turns list.")

    turns = []
    seen_turn_ids = set()
    for index, source in enumerate(source_turns, start=1):
        if not isinstance(source, dict):
            raise ValueError(f"Transcript turn {index} must be a JSON object.")
        speaker_id = str(source.get("speaker_id") or "SPEAKER_UNKNOWN").strip()
        start = _number(source.get("start"), f"Turn {index} start")
        end = _number(source.get("end"), f"Turn {index} end")
        if start < 0 or end < start:
            raise ValueError(f"Transcript turn {index} has an invalid time range.")

        source_words = source.get("words")
        if not isinstance(source_words, list) or not source_words:
            raise ValueError(
                f"Transcript turn {index} has no timed words; "
                "speaker-window analysis requires word timestamps."
            )
        words = []
        for word_index, source_word in enumerate(source_words, start=1):
            if not isinstance(source_word, dict):
                raise ValueError(
                    f"Transcript turn {index} word {word_index} must be a JSON object."
                )
            word_start = _number(
                source_word.get("start"),
                f"Turn {index} word {word_index} start",
            )
            word_end = _number(
                source_word.get("end"),
                f"Turn {index} word {word_index} end",
            )
            if word_start < 0 or word_end <= word_start:
                raise ValueError(
                    f"Transcript turn {index} word {word_index} "
                    "has an invalid time range."
                )
            word_speaker_id = str(
                source_word.get("speaker_id") or speaker_id
            ).strip()
            if word_speaker_id != speaker_id:
                raise ValueError(
                    f"Turn {index} word speaker {word_speaker_id} "
                    f"does not match turn speaker {speaker_id}."
                )
            words.append({
                "text": str(source_word.get("text") or "").strip(),
                "start": word_start,
                "end": word_end,
                "speaker_id": speaker_id,
            })

        source_text = source.get("text")
        if source_text is not None and not isinstance(source_text, str):
            raise ValueError(f"Transcript turn {index} text must be a string.")
        text = source_text if isinstance(source_text, str) else ""
        if not text.strip():
            text = " ".join(word["text"] for word in words if word["text"])
        turn_id = str(source.get("turn_id") or f"TURN_{index:04d}")
        if turn_id in seen_turn_ids:
            raise ValueError(f"Transcript contains duplicate turn ID {turn_id}.")
        seen_turn_ids.add(turn_id)
        turns.append({
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "start": start,
            "end": end,
            "text": text,
            "words": words,
            "overlap": bool(source.get("overlap", False)),
        })

    return {
        "recording_id": transcript.get("recording_id"),
        "duration_seconds": transcript.get("duration_seconds"),
        "turns": turns,
    }


def select_transcript_interval(
    diarization: dict[str, Any],
    start_seconds: float,
    duration_seconds: float | None,
) -> dict[str, Any]:
    if start_seconds < 0:
        raise ValueError("Start time must be non-negative.")
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("Duration must be greater than zero.")
    end_seconds = (
        start_seconds + duration_seconds
        if duration_seconds is not None
        else math.inf
    )
    if start_seconds == 0 and duration_seconds is None:
        return diarization

    selected_turns = []
    for turn in diarization["turns"]:
        selected_words = []
        for word in turn["words"]:
            start = max(start_seconds, float(word["start"]))
            end = min(end_seconds, float(word["end"]))
            if end <= start:
                continue
            selected_words.append({
                **word,
                "start": start,
                "end": end,
            })
        if not selected_words:
            continue

        text = turn["text"]
        if len(selected_words) != len(turn["words"]):
            text = " ".join(
                word["text"] for word in selected_words if word["text"]
            )
        selected_turns.append({
            **turn,
            "start": max(start_seconds, float(turn["start"])),
            "end": min(end_seconds, float(turn["end"])),
            "text": text,
            "words": selected_words,
        })

    if not selected_turns:
        requested_end = (
            f"{end_seconds:.3f}" if math.isfinite(end_seconds) else "video end"
        )
        raise ValueError(
            f"No timed speech exists between {start_seconds:.3f}s "
            f"and {requested_end}."
        )
    return {
        **diarization,
        "turns": selected_turns,
        "analysis_interval": {
            "start_seconds": start_seconds,
            "end_seconds": (
                end_seconds if math.isfinite(end_seconds) else None
            ),
        },
    }


def _merge_ranges(
    ranges: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
    return merged


def _speech_ranges(turn: dict[str, Any]) -> list[tuple[float, float]]:
    return _merge_ranges([
        (float(word["start"]), float(word["end"]))
        for word in turn["words"]
        if float(word["end"]) > float(word["start"])
    ])


def _support_by_name(
    speech_ranges: list[tuple[float, float]],
    timeline: dict[str, Any],
    signal: str,
    minimum_mic_confidence: float = MIC_EVIDENCE_MIN_CONFIDENCE,
    minimum_camera_confidence: float | None = None,
) -> dict[str, float]:
    tiles = timeline.get("tiles")
    if not isinstance(tiles, dict):
        raise ValueError("Mic-state timeline must contain a tiles object.")
    tile_records = []
    for name, records in tiles.items():
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            start = _number(record.get("start"), "Tile interval start")
            end = _number(record.get("end"), "Tile interval end")
            if end > start:
                tile_records.append((str(name), start, end, record))

    support: dict[str, float] = defaultdict(float)
    for speech_start, speech_end in speech_ranges:
        boundaries = {speech_start, speech_end}
        for _, start, end, _ in tile_records:
            if start < speech_end and end > speech_start:
                boundaries.add(max(speech_start, start))
                boundaries.add(min(speech_end, end))
        ordered = sorted(boundaries)
        for left, right in zip(ordered, ordered[1:]):
            if right <= left:
                continue
            midpoint = (left + right) / 2.0
            active = [
                (name, record)
                for name, start, end, record in tile_records
                if start <= midpoint < end
            ]
            if not active:
                continue
            if any(
                record.get("validated") is not True
                or record.get("name_unresolved") is True
                for _, record in active
            ):
                continue
            camera_off_signal = signal in (
                "mic_on_camera_off",
                "highlight_border_camera_off",
            )
            if signal in (
                "mic_on_camera_on",
                "mic_on_camera_off",
                "highlight_border_camera_off",
            ) and any(
                record.get("camera_on") not in (True, False)
                or float(record.get("camera_confidence") or 0.0)
                < (
                    minimum_camera_confidence
                    if minimum_camera_confidence is not None
                    else minimum_mic_confidence
                )
                or (
                    camera_off_signal
                    and (
                        record.get("camera_icon_score") is None
                        or (
                            record.get("camera_on") is False
                        ) != (
                            float(record["camera_icon_score"])
                            >= ICON_MATCH_THRESHOLD
                        )
                    )
                )
                or (
                    signal == "mic_on_camera_on"
                    and record.get("camera_state_conflict") is True
                )
                for _, record in active
            ):
                continue
            if signal == "mic_on":
                if any(
                    record.get("mic_on") is None
                    or float(record.get("confidence") or 0.0)
                    < minimum_mic_confidence
                    for _, record in active
                ):
                    continue
                selected = {
                    name
                    for name, record in active
                    if record.get("mic_on") is True
                }
            elif signal in ("mic_on_camera_on", "mic_on_camera_off"):
                if any(
                    record.get("mic_on") is None
                    or float(record.get("confidence") or 0.0)
                    < minimum_mic_confidence
                    or (
                        signal == "mic_on_camera_off"
                        and (
                            record.get("mic_icon_score") is None
                            or (
                                record.get("mic_on") is False
                            ) != (
                                float(record["mic_icon_score"])
                                >= ICON_MATCH_THRESHOLD
                            )
                        )
                    )
                    for _, record in active
                ):
                    continue
                selected = {
                    name
                    for name, record in active
                    if record.get("mic_on") is True
                    and record.get("camera_on")
                    is (signal == "mic_on_camera_on")
                }
            elif signal == "highlight_border_camera_off":
                selected = {
                    name
                    for name, record in active
                    if record.get("highlight_border") is True
                    and record.get("mic_on") is True
                    and float(record.get("confidence") or 0.0)
                    >= minimum_mic_confidence
                    and record.get("mic_icon_score") is not None
                    and float(record["mic_icon_score"])
                    < ICON_MATCH_THRESHOLD
                    and record.get("camera_on") is False
                }
            else:
                selected = {
                    name
                    for name, record in active
                    if record.get("highlight_border") is True
                }
            if len(selected) == 1:
                support[next(iter(selected))] += right - left
    return dict(support)


def _mic_candidate_evidence(
    speech_ranges: list[tuple[float, float]],
    timeline: dict[str, Any],
) -> list[dict[str, Any]]:
    tiles = timeline.get("tiles")
    if not isinstance(tiles, dict):
        raise ValueError("Mic-state timeline must contain a tiles object.")
    speech_seconds = sum(end - start for start, end in speech_ranges)
    if speech_seconds <= 0:
        return []

    evidence: dict[str, dict[str, Any]] = {}
    for name, records in tiles.items():
        if not isinstance(name, str):
            continue
        name = name.strip()
        if (
            not name
            or name.startswith("Tile_")
            or name.casefold() == "unknown"
            or _is_truncated_name(name)
        ):
            continue
        if not isinstance(records, list):
            continue
        for record in records:
            if (
                not isinstance(record, dict)
                or record.get("mic_on") is not True
                or record.get("camera_on") is not False
                or record.get("validated") is not True
                or record.get("name_unresolved") is True
            ):
                continue
            mic_confidence = _number(
                record.get("confidence") or 0.0,
                "Tile-state confidence",
            )
            camera_confidence = _number(
                record.get("camera_confidence") or 0.0,
                "Camera-state confidence",
            )
            if (
                record.get("mic_icon_score") is None
                or record.get("camera_icon_score") is None
            ):
                continue
            mic_icon_score = _number(
                record.get("mic_icon_score"),
                "Microphone icon score",
            )
            camera_icon_score = _number(
                record.get("camera_icon_score"),
                "Camera icon score",
            )
            mic_icon_agreement = record.get("mic_icon_agreement")
            mic_icon_samples = record.get("mic_icon_samples")
            reliable_unmuted_icon = (
                mic_icon_score < ICON_MATCH_THRESHOLD
                and mic_icon_agreement is not None
                and mic_icon_samples is not None
                and _number(
                    mic_icon_agreement,
                    "Microphone icon agreement",
                ) >= 1.0
                and _number(
                    mic_icon_samples,
                    "Microphone icon sample count",
                ) >= 3
            )
            if (
                mic_icon_score >= ICON_MATCH_THRESHOLD
                or camera_icon_score < ICON_MATCH_THRESHOLD
                or camera_confidence < MIC_EVIDENCE_MIN_CONFIDENCE
                or (
                    mic_confidence < MIC_EVIDENCE_MIN_CONFIDENCE
                    and not reliable_unmuted_icon
                )
            ):
                continue
            start = _number(record.get("start"), "Tile interval start")
            end = _number(record.get("end"), "Tile interval end")
            if end <= start:
                continue
            overlap = sum(
                max(0.0, min(speech_end, end) - max(speech_start, start))
                for speech_start, speech_end in speech_ranges
            )
            if overlap <= 0:
                continue
            item = evidence.setdefault(name, {
                "name": name,
                "overlap_seconds": 0.0,
                "max_state_confidence": 0.0,
                "max_camera_confidence": 0.0,
                "mic_on": True,
                "camera_on": False,
                "validated": True,
                "name_unresolved": False,
                "max_mic_icon_score": 0.0,
                "max_camera_icon_score": 0.0,
                "mic_icon_agreement": None,
                "mic_icon_samples": None,
                "mic_confidence_basis": set(),
                "mic_icon_validation_sources": set(),
                "camera_motion_conflict_observed": False,
            })
            item["overlap_seconds"] += overlap
            item["max_state_confidence"] = max(
                float(item["max_state_confidence"]),
                mic_confidence,
            )
            item["max_camera_confidence"] = max(
                float(item["max_camera_confidence"]),
                camera_confidence,
            )
            item["max_mic_icon_score"] = max(
                float(item["max_mic_icon_score"]),
                mic_icon_score,
            )
            item["max_camera_icon_score"] = max(
                float(item["max_camera_icon_score"]),
                camera_icon_score,
            )
            if mic_icon_agreement is not None:
                agreement = _number(
                    mic_icon_agreement,
                    "Microphone icon agreement",
                )
                previous_agreement = item["mic_icon_agreement"]
                item["mic_icon_agreement"] = (
                    agreement
                    if previous_agreement is None
                    else min(float(previous_agreement), agreement)
                )
            if mic_icon_samples is not None:
                samples = int(_number(
                    mic_icon_samples,
                    "Microphone icon sample count",
                ))
                previous_samples = item["mic_icon_samples"]
                item["mic_icon_samples"] = (
                    samples
                    if previous_samples is None
                    else min(int(previous_samples), samples)
                )
            validation_source = record.get("mic_icon_validation_source")
            if isinstance(validation_source, str) and validation_source:
                item["mic_icon_validation_sources"].add(validation_source)
            item["mic_confidence_basis"].add(
                "confidence_threshold"
                if mic_confidence >= MIC_EVIDENCE_MIN_CONFIDENCE
                else "stable_icon_absence"
            )
            item["camera_motion_conflict_observed"] = (
                item["camera_motion_conflict_observed"]
                or record.get("camera_state_conflict") is True
            )

    candidates = []
    for item in evidence.values():
        overlap_seconds = min(
            float(item["overlap_seconds"]),
            speech_seconds,
        )
        speech_coverage = (
            overlap_seconds / speech_seconds
            if speech_seconds > 0
            else 0.0
        )
        if overlap_seconds < 1.0 or speech_coverage < 0.5:
            continue
        candidates.append({
            "name": item["name"],
            "overlap_seconds": round(overlap_seconds, 3),
            "speech_coverage": round(
                min(overlap_seconds / speech_seconds, 1.0),
                3,
            ),
            "max_state_confidence": round(
                float(item["max_state_confidence"]),
                3,
            ),
            "max_camera_confidence": round(
                float(item["max_camera_confidence"]),
                3,
            ),
            "max_mic_icon_score": round(
                float(item["max_mic_icon_score"]),
                4,
            ),
            "max_camera_icon_score": round(
                float(item["max_camera_icon_score"]),
                4,
            ),
            "mic_icon_agreement": (
                round(float(item["mic_icon_agreement"]), 3)
                if item["mic_icon_agreement"] is not None
                else None
            ),
            "mic_icon_samples": item["mic_icon_samples"],
            "mic_confidence_basis": sorted(item["mic_confidence_basis"]),
            "mic_icon_validation_sources": sorted(
                item["mic_icon_validation_sources"]
            ),
            "camera_motion_conflict_observed": (
                item["camera_motion_conflict_observed"]
            ),
            "mic_on": item["mic_on"],
            "camera_on": item["camera_on"],
            "validated": item["validated"],
        })
    return sorted(
        candidates,
        key=lambda item: (-item["overlap_seconds"], item["name"]),
    )


def _best_candidate(
    support: dict[str, float],
    speech_seconds: float,
) -> tuple[str, float] | None:
    if speech_seconds <= 0 or not support:
        return None
    ranked = sorted(support.items(), key=lambda item: (-item[1], item[0]))
    name, seconds = ranked[0]
    minimum_support = min(1.0, speech_seconds * 0.5)
    if seconds < minimum_support or seconds / speech_seconds < 0.5:
        return None
    if len(ranked) > 1 and ranked[1][1] > 0 and seconds < ranked[1][1] * 1.5:
        return None
    if name.startswith("Tile_"):
        return None
    return name, seconds


def _verified_gallery_for_tile(
    labels: list[dict[str, Any]],
    tile_index: int,
    participant_name: str,
) -> bool:
    named_cells: dict[tuple[int, int], dict[str, Any]] = {}
    matching_tile = False
    for label in labels:
        row = label.get("row")
        column = label.get("column")
        label_tile_index = label.get("tile_index")
        name = label.get("speaker_name")
        confidence = label.get("ocr_confidence")
        if (
            not isinstance(row, int)
            or isinstance(row, bool)
            or row < 0
            or not isinstance(column, int)
            or isinstance(column, bool)
            or column < 0
            or not isinstance(label_tile_index, int)
            or isinstance(label_tile_index, bool)
            or not isinstance(name, str)
            or not name.strip()
            or name.strip().casefold() == "unknown"
            or name.strip().startswith("Tile_")
            or _is_truncated_name(name.strip())
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or float(confidence) < 0.8
        ):
            continue
        named_cells[(row, column)] = label
        if (
            label_tile_index == tile_index
            and name.strip() == participant_name
        ):
            matching_tile = True

    row_columns: dict[int, set[int]] = defaultdict(set)
    for row, column in named_cells:
        row_columns[row].add(column)
    return bool(
        matching_tile
        and len(named_cells) >= 8
        and len(row_columns) >= 2
        and len({column for _, column in named_cells}) >= 3
        and sum(len(columns) >= 3 for columns in row_columns.values()) >= 2
    )


def rank_talknet_visual_candidates(
    turn: dict[str, Any],
    speaker_timestamps: dict[str, Any],
    prediction_data: dict[str, Any],
    timeline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    speech_ranges = _speech_ranges(turn)
    speech_seconds = sum(end - start for start, end in speech_ranges)
    intervals = speaker_timestamps.get("speaker_intervals")
    tile_labels = speaker_timestamps.get("tile_labels")
    track_tile_observations = speaker_timestamps.get(
        "track_tile_observations"
    )
    layout_references = speaker_timestamps.get("layout_validation_seconds")
    frames = prediction_data.get("frames")
    if intervals is None:
        intervals = []
    elif not isinstance(intervals, list):
        raise ValueError("Speaker timestamps must contain speaker_intervals.")
    if tile_labels is not None and not isinstance(tile_labels, list):
        raise ValueError("Speaker timestamps tile_labels must be a list.")
    if (
        track_tile_observations is not None
        and not isinstance(track_tile_observations, list)
    ):
        raise ValueError("track_tile_observations must be a list.")
    if not isinstance(frames, list):
        raise ValueError("TalkNet predictions must contain a frames list.")

    tile_labels_by_timestamp: dict[float, list[tuple[int, dict[str, Any]]]] = (
        defaultdict(list)
    )
    labels_have_timestamps = bool(tile_labels) and all(
        isinstance(label, dict) and label.get("timestamp_seconds") is not None
        for label in tile_labels
    )
    if labels_have_timestamps:
        for label_index, label in enumerate(tile_labels):
            tile_timestamp = _number(
                label["timestamp_seconds"],
                "Tile-label timestamp",
            )
            tile_labels_by_timestamp[tile_timestamp].append(
                (label_index, label)
            )
    elif tile_labels:
        if any(
            not isinstance(label, dict)
            or label.get("timestamp_seconds") is not None
            for label in tile_labels
        ):
            raise ValueError(
                "Tile labels must either all have timestamps or all omit them."
            )
        if not isinstance(layout_references, list):
            layout_references = []
        references = [
            _number(value, "Layout reference timestamp")
            for value in layout_references
        ]
        if references != sorted(set(references)):
            raise ValueError("Layout reference timestamps must be ordered and unique.")
        groups: list[list[tuple[int, dict[str, Any]]]] = []
        current_group: list[tuple[int, dict[str, Any]]] = []
        for label_index, label in enumerate(tile_labels):
            tile_index = label.get("tile_index")
            if not isinstance(tile_index, int) or isinstance(tile_index, bool):
                raise ValueError(
                    "Untimestamped tile labels require integer tile_index values."
                )
            if tile_index == 0 and current_group:
                groups.append(current_group)
                current_group = []
            current_group.append((label_index, label))
        if current_group:
            groups.append(current_group)
        if len(groups) != len(references):
            raise ValueError(
                "The number of implicit tile-label groups does not match "
                "layout_validation_seconds."
            )
        for timestamp, group in zip(references, groups):
            indices = [label.get("tile_index") for _, label in group]
            if indices != list(range(len(group))):
                raise ValueError(
                    "Implicit tile-label groups must contain ordered tile indices "
                    "starting at zero."
                )
            tile_labels_by_timestamp[timestamp].extend(group)

    observations_by_frame_track: dict[
        tuple[int, float, str],
        list[dict[str, Any]],
    ] = defaultdict(list)
    for observation in track_tile_observations or []:
        if not isinstance(observation, dict):
            raise ValueError("Track-to-tile observations must contain objects.")
        frame_number = _integer(
            observation.get("frame_number"),
            "Track-to-tile frame number",
        )
        observation_timestamp = _number(
            observation.get("timestamp_seconds"),
            "Track-to-tile timestamp",
        )
        observation_track_id = observation.get("track_id")
        if observation_track_id is None:
            raise ValueError("Track-to-tile observations require a track_id.")
        observations_by_frame_track[
            (frame_number, observation_timestamp, str(observation_track_id))
        ].append(observation)

    source_fps = _number(
        prediction_data.get("source_fps"),
        "TalkNet source FPS",
    )
    face_detection_stride_value = _number(
        prediction_data.get("face_detection_stride"),
        "TalkNet face-detection stride",
    )
    face_detection_stride = int(face_detection_stride_value)
    if face_detection_stride != face_detection_stride_value:
        raise ValueError("TalkNet face-detection stride must be an integer.")
    if source_fps <= 0 or face_detection_stride < 1:
        raise ValueError("TalkNet FPS and face-detection stride must be positive.")

    frame_evidence = []
    wins_by_name: dict[str, int] = defaultdict(int)
    positive_frames_by_name: dict[str, int] = defaultdict(int)
    rank_counts_by_name: dict[str, dict[int, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    seen_frame_numbers: set[int] = set()
    observed_frame_count = 0
    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError("Each TalkNet frame must be a JSON object.")
        timestamp = _number(
            frame.get("timestamp_seconds"),
            f"TalkNet frame {frame_index} timestamp",
        )
        if not any(start <= timestamp < end for start, end in speech_ranges):
            continue
        faces = frame.get("faces")
        if not isinstance(faces, list):
            raise ValueError("TalkNet frames must contain faces lists.")
        if not faces:
            continue

        frame_number_value = frame.get("frame_number")
        frame_number = (
            _integer(frame_number_value, "TalkNet frame number")
            if frame_number_value is not None
            else frame_index
        )
        if frame_number in seen_frame_numbers:
            raise ValueError(f"TalkNet predictions repeat frame {frame_number}.")
        seen_frame_numbers.add(frame_number)
        observed_frame_count += 1

        face_evidence = []
        seen_track_ids: set[str] = set()
        incomplete = False
        for face in faces:
            if not isinstance(face, dict):
                raise ValueError("Each TalkNet face prediction must be an object.")
            track_id = face.get("track_id")
            raw_score_value = face.get("raw_score")
            speaking = face.get("speaking")
            if (
                track_id is None
                or isinstance(raw_score_value, bool)
                or not isinstance(raw_score_value, (int, float))
                or not math.isfinite(float(raw_score_value))
                or not isinstance(speaking, bool)
            ):
                incomplete = True
                face_evidence.append({
                    "track_id": track_id,
                    "raw_score": None,
                    "speaking": speaking if isinstance(speaking, bool) else None,
                    "participant_name": None,
                    "tile_index": None,
                    "tile_box": None,
                    "mapping_status": "missing_raw_score_or_track",
                })
                continue

            track_key = str(track_id)
            if track_key in seen_track_ids:
                incomplete = True
            seen_track_ids.add(track_key)
            raw_score = float(raw_score_value)
            if (raw_score >= 0) != speaking:
                incomplete = True

            face_box = {}
            for coordinate in ("x1", "y1", "x2", "y2"):
                coordinate_value = face.get(coordinate)
                if coordinate_value is None:
                    face_box = {}
                    break
                face_box[coordinate] = _number(
                    coordinate_value,
                    f"TalkNet face {coordinate}",
                )
            if face_box and (
                face_box["x2"] < face_box["x1"]
                or face_box["y2"] < face_box["y1"]
            ):
                face_box = {}
            active_intervals = []
            for interval in intervals:
                if not isinstance(interval, dict):
                    raise ValueError("Speaker intervals must contain objects.")
                interval_track_id = interval.get("track_id")
                if interval_track_id is None or str(interval_track_id) != track_key:
                    continue
                interval_start = _number(
                    interval.get("start", interval.get("start_seconds")),
                    "Named interval start",
                )
                interval_end = _number(
                    interval.get("end", interval.get("end_seconds")),
                    "Named interval end",
                )
                if interval_start <= timestamp < interval_end:
                    active_intervals.append(interval)

            participant_name = None
            tile_index = None
            tile_box = None
            tile_observed_at = None
            tile_label_index = None
            identity_confidence = None
            gallery_layout_verified = False
            mapping_status = "missing_timestamped_tile_labels"
            frame_track_observations = observations_by_frame_track.get(
                (frame_number, timestamp, track_key),
                [],
            )
            labels_at_timestamp = tile_labels_by_timestamp.get(timestamp, [])
            if len(frame_track_observations) > 1:
                mapping_status = "ambiguous_track_tile_observation"
            elif frame_track_observations:
                observation = frame_track_observations[0]
                observation_status = observation.get("mapping_status")
                observation_name = observation.get("speaker_name")
                observation_box = observation.get("face_box")
                observation_tile_box = observation.get("tile_box")
                if observation_status != "mapped":
                    mapping_status = str(
                        observation_status or "unresolved_track_tile_observation"
                    )
                elif (
                    not isinstance(observation_name, str)
                    or not observation_name.strip()
                    or observation_name.strip().casefold() == "unknown"
                    or observation_name.strip().startswith("Tile_")
                    or _is_truncated_name(observation_name.strip())
                    or not isinstance(observation_box, dict)
                    or not isinstance(observation_tile_box, dict)
                    or not isinstance(observation.get("tile_index"), int)
                    or isinstance(observation.get("tile_index"), bool)
                    or not face_box
                ):
                    mapping_status = "invalid_track_tile_observation"
                elif (
                    isinstance(observation.get("raw_score"), bool)
                    or not isinstance(observation.get("raw_score"), (int, float))
                    or float(observation["raw_score"]) != raw_score
                    or observation.get("speaking") is not speaking
                ):
                    mapping_status = "track_tile_prediction_mismatch"
                else:
                    normalized_observation_box = {
                        coordinate: _number(
                            observation_box.get(coordinate),
                            f"Observed face {coordinate}",
                        )
                        for coordinate in ("x1", "y1", "x2", "y2")
                    }
                    normalized_observation_tile = {
                        coordinate: _number(
                            observation_tile_box.get(coordinate),
                            f"Observed tile {coordinate}",
                        )
                        for coordinate in ("x1", "y1", "x2", "y2")
                    }
                    center_x = (face_box["x1"] + face_box["x2"]) / 2
                    center_y = (face_box["y1"] + face_box["y2"]) / 2
                    interval_names = {
                        interval.get("speaker_name").strip()
                        for interval in active_intervals
                        if (
                            isinstance(interval.get("speaker_name"), str)
                            and interval.get("speaker_name").strip()
                        )
                    }
                    if (
                        normalized_observation_box != face_box
                        or not (
                            normalized_observation_tile["x1"]
                            <= center_x
                            <= normalized_observation_tile["x2"]
                            and normalized_observation_tile["y1"]
                            <= center_y
                            <= normalized_observation_tile["y2"]
                        )
                    ):
                        mapping_status = "track_tile_geometry_mismatch"
                    elif (
                        len(interval_names) > 1
                        or interval_names
                        and observation_name.strip() not in interval_names
                    ):
                        mapping_status = "track_tile_name_mismatch"
                    else:
                        participant_name = observation_name.strip()
                        tile_index = observation.get("tile_index")
                        tile_box = normalized_observation_tile
                        tile_observed_at = _number(
                            observation.get(
                                "tile_observed_at_seconds",
                                observation_timestamp,
                            ),
                            "Observed tile-label timestamp",
                        )
                        identity_confidence = observation.get("ocr_confidence")
                        mapping_status = "mapped"
                        gallery_layout_verified = _verified_gallery_for_tile(
                            [
                                label
                                for _, label in tile_labels_by_timestamp.get(
                                    tile_observed_at,
                                    [],
                                )
                            ],
                            tile_index,
                            participant_name,
                        )
            elif labels_at_timestamp and not face_box:
                mapping_status = "missing_or_invalid_face_box"
            elif labels_at_timestamp:
                center_x = (face_box["x1"] + face_box["x2"]) / 2
                center_y = (face_box["y1"] + face_box["y2"]) / 2
                containing_labels = []
                for label_index, label in labels_at_timestamp:
                    label_box = label.get("tile_box")
                    if not isinstance(label_box, dict):
                        continue
                    normalized_box = {
                        coordinate: _number(
                            label_box.get(coordinate),
                            f"Tile-label box {coordinate}",
                        )
                        for coordinate in ("x1", "y1", "x2", "y2")
                    }
                    if (
                        normalized_box["x1"] <= center_x <= normalized_box["x2"]
                        and normalized_box["y1"] <= center_y <= normalized_box["y2"]
                    ):
                        containing_labels.append(
                            (label_index, label, normalized_box)
                        )

                if len(containing_labels) > 1:
                    mapping_status = "ambiguous_tile_match"
                elif not containing_labels:
                    mapping_status = "face_center_outside_mapped_tile"
                else:
                    label_index, label, tile_box_value = containing_labels[0]
                    label_name = label.get("speaker_name")
                    label_tile_index = label.get("tile_index")
                    if (
                        not isinstance(label_name, str)
                        or not label_name.strip()
                        or label_name.strip().casefold() == "unknown"
                        or label_name.strip().startswith("Tile_")
                        or _is_truncated_name(label_name.strip())
                        or not isinstance(label_tile_index, int)
                        or isinstance(label_tile_index, bool)
                    ):
                        mapping_status = "unresolved_participant_name"
                    else:
                        interval_names = {
                            interval.get("speaker_name").strip()
                            for interval in active_intervals
                            if (
                                isinstance(interval.get("speaker_name"), str)
                                and interval.get("speaker_name").strip()
                            )
                        }
                        if (
                            len(interval_names) > 1
                            or interval_names
                            and label_name.strip() not in interval_names
                        ):
                            mapping_status = "track_tile_name_mismatch"
                        else:
                            participant_name = label_name.strip()
                            tile_index = label_tile_index
                            tile_label_index = label_index
                            tile_box = tile_box_value
                            tile_observed_at = timestamp
                            identity_confidence = label.get("ocr_confidence")
                            mapping_status = "mapped"
                            gallery_layout_verified = _verified_gallery_for_tile(
                                [
                                    candidate
                                    for _, candidate in labels_at_timestamp
                                ],
                                tile_index,
                                participant_name,
                            )

            if (
                participant_name is not None
                and timeline is not None
                and not _participant_camera_is_live(
                    participant_name,
                    timestamp,
                    timeline,
                )
            ):
                if not (
                    gallery_layout_verified
                    and speaking
                    and raw_score >= 0
                ):
                    participant_name = None
                    mapping_status = "camera_not_live_or_unverified"
                else:
                    mapping_status = "mapped_verified_multi_person_gallery"

            face_evidence.append({
                "track_id": track_id,
                "raw_score": raw_score,
                "speaking": speaking,
                "face_box": face_box or None,
                "positive_candidate": speaking and raw_score >= 0,
                "participant_name": participant_name,
                "tile_index": tile_index,
                "tile_label_index": tile_label_index,
                "tile_box": tile_box,
                "tile_observed_at_seconds": tile_observed_at,
                "identity_confidence": identity_confidence,
                "gallery_layout_verified": gallery_layout_verified,
                "mapping_status": mapping_status,
            })

        frame_result: dict[str, Any] = {
            "timestamp_seconds": timestamp,
            "frame_number": frame_number,
            "faces": face_evidence,
        }
        positive_faces = [
            item
            for item in face_evidence
            if item.get("positive_candidate") is True
        ]
        if incomplete:
            frame_result["status"] = "incomplete_or_inconsistent_raw_evidence"
        elif not positive_faces:
            frame_result["status"] = "no_positive_candidate"
        else:
            best_score = max(float(item["raw_score"]) for item in positive_faces)
            winners = [
                item
                for item in positive_faces
                if float(item["raw_score"]) == best_score
            ]
            ranked_faces = sorted(
                positive_faces,
                key=lambda item: -float(item["raw_score"]),
            )
            previous_score = None
            rank_position = 0
            rank_by_name: dict[str, int] = {}
            for position, item in enumerate(
                ranked_faces,
                start=1,
            ):
                score = float(item["raw_score"])
                if previous_score is None or score != previous_score:
                    rank_position = position
                participant_name = item.get("participant_name")
                if isinstance(participant_name, str):
                    rank_by_name[participant_name] = min(
                        rank_position,
                        rank_by_name.get(participant_name, rank_position),
                    )
                previous_score = score
            for participant_name, position in rank_by_name.items():
                rank_counts_by_name[participant_name][position] += 1
                positive_frames_by_name[participant_name] += 1
            if len(winners) != 1:
                frame_result["status"] = "tied_positive_maximum"
            else:
                winner = winners[0]
                winner_name = winner.get("participant_name")
                if not isinstance(winner_name, str):
                    frame_result["status"] = winner["mapping_status"]
                else:
                    wins_by_name[winner_name] += 1
                    frame_result["status"] = "unique_positive_maximum"
                    frame_result["winning_track_id"] = winner["track_id"]
                    frame_result["winning_participant_name"] = winner_name
        frame_evidence.append(frame_result)

    names = sorted(
        positive_frames_by_name,
        key=lambda name: (
            tuple(
                -rank_counts_by_name[name].get(position, 0)
                for position in range(
                    1,
                    max(
                        (
                            max(counts, default=0)
                            for counts in rank_counts_by_name.values()
                        ),
                        default=0,
                    ) + 1,
                )
            ),
            name.casefold(),
        ),
    )
    winner_ranking = sorted(
        wins_by_name.items(),
        key=lambda item: (-item[1], item[0].casefold()),
    )
    winner_count = winner_ranking[0][1] if winner_ranking else 0
    second_count = winner_ranking[1][1] if len(winner_ranking) > 1 else 0
    support_seconds = min(
        winner_count * face_detection_stride / source_fps,
        speech_seconds,
    )
    coverage = support_seconds / speech_seconds if speech_seconds else 0.0
    dominance = winner_count / second_count if second_count else None
    confident = bool(
        winner_ranking
        and coverage >= 0.5
        and (second_count == 0 or dominance is not None and dominance >= 1.5)
    )
    ranked_candidates = [
        {
            "speaker_name": name,
            "unique_max_frame_count": wins_by_name.get(name, 0),
            "positive_frame_count": positive_frames_by_name[name],
            "rank_position_counts": {
                str(position): count
                for position, count in sorted(
                    rank_counts_by_name[name].items()
                )
            },
        }
        for name in names
    ]
    return {
        "method": "unique_positive_max_per_timestamp",
        "ranking_basis": (
            "Per-frame raw-score rank counts; raw scores are compared only "
            "within the same timestamp."
        ),
        "speaker_name": winner_ranking[0][0] if confident else None,
        "ranked_names": names if confident else [],
        "ranked_candidates": ranked_candidates,
        "observed_frame_count": observed_frame_count,
        "positive_mapped_winner_count": sum(wins_by_name.values()),
        "overlap_seconds": round(support_seconds, 3),
        "speech_coverage": round(coverage, 3),
        "dominance_ratio": (
            round(dominance, 3) if dominance is not None else None
        ),
        "confident": confident,
        "frame_evidence": frame_evidence,
    }


def _participant_camera_is_live(
    participant_name: str,
    timestamp: float,
    timeline: dict[str, Any],
) -> bool:
    tiles = timeline.get("tiles")
    if not isinstance(tiles, dict):
        raise ValueError("Mic-state timeline must contain a tiles object.")
    records = tiles.get(participant_name)
    if not isinstance(records, list):
        return False
    active_records = [
        record
        for record in records
        if (
            isinstance(record, dict)
            and _number(record.get("start"), "Tile interval start")
            <= timestamp
            < _number(record.get("end"), "Tile interval end")
        )
    ]
    return bool(
        len(active_records) == 1
        and active_records[0].get("validated") is True
        and active_records[0].get("name_unresolved") is not True
        and active_records[0].get("camera_on") is True
        and active_records[0].get("motion_camera_on") is True
        and active_records[0].get("camera_state_conflict") is not True
        and _number(
            active_records[0].get("camera_confidence", 0.0),
            "Camera confidence",
        ) >= MIC_EVIDENCE_MIN_CONFIDENCE
    )


def _turn_candidates(
    diarization: dict[str, Any],
    timeline: dict[str, Any],
    speaker_timestamps: dict[str, Any] | None,
    talknet_predictions: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if talknet_predictions is not None and speaker_timestamps is None:
        raise ValueError(
            "TalkNet frame predictions require matching named speaker intervals."
        )
    turns = diarization["turns"]
    visual_names = ["Unknown"] * len(turns)
    visual_evidence: list[dict[str, Any]] = [{} for _ in turns]
    if speaker_timestamps is not None:
        visual_names, visual_evidence = infer_speaker_names(
            diarization,
            speaker_timestamps,
        )
        for index, name in enumerate(visual_names):
            evidence_item = visual_evidence[index]
            coverage = _number(
                evidence_item.get("speech_coverage", 0.0),
                "Visual speech coverage",
            )
            dominance = evidence_item.get("dominance_ratio")
            reliable_dominance = (
                dominance is None
                or _number(dominance, "Visual dominance ratio") >= 1.5
            )
            if (
                name != "Unknown"
                and (
                    evidence_item.get("confident") is not True
                    or coverage < 0.5
                    or not reliable_dominance
                )
            ):
                visual_names[index] = "Unknown"
                evidence_item["reason"] = (
                    "The webcam-ON match is not sufficiently speech-aligned "
                    "or dominant."
                )
            if _is_truncated_name(name):
                visual_names[index] = "Unknown"
                visual_evidence[index]["name_unresolved"] = True
                visual_evidence[index]["reason"] = (
                    "The matched participant tile name is truncated."
                )

    results = []
    for index, turn in enumerate(turns):
        visual_name = visual_names[index]
        speech_ranges = _speech_ranges(turn)
        speech_seconds = sum(end - start for start, end in speech_ranges)
        result: dict[str, Any] = {
            "turn_id": turn["turn_id"],
            "speaker_id": turn["speaker_id"],
            "candidate_name": None,
            "method": None,
            "status": "UNKNOWN",
            "speech_seconds": round(speech_seconds, 3),
            "highlight_support_seconds": 0.0,
            "unique_mic_support_seconds": 0.0,
            "verified_mic_support_seconds": 0.0,
            "verified_mic_name": None,
            "camera_on_mic_support_seconds": 0.0,
            "camera_on_mic_name": None,
            "mic_candidate_evidence": _mic_candidate_evidence(
                speech_ranges,
                timeline,
            ),
        }
        if turn.get("overlap"):
            result["status"] = "AMBIGUOUS"
            result["reason"] = "The audio diarization marks this turn as overlapping."
            results.append(result)
            continue

        highlight_support = _support_by_name(
            speech_ranges,
            timeline,
            "highlight_border_camera_off",
        )
        mic_support = _support_by_name(
            speech_ranges,
            timeline,
            "mic_on_camera_off",
        )
        verified_mic_support = _support_by_name(
            speech_ranges,
            timeline,
            "mic_on_camera_off",
            minimum_mic_confidence=0.9,
            minimum_camera_confidence=MIC_EVIDENCE_MIN_CONFIDENCE,
        )
        camera_on_mic_support = _support_by_name(
            speech_ranges,
            timeline,
            "mic_on_camera_on",
            minimum_mic_confidence=0.9,
        )
        result["highlight_support_seconds"] = round(
            max(highlight_support.values(), default=0.0),
            3,
        )
        result["unique_mic_support_seconds"] = round(
            max(mic_support.values(), default=0.0),
            3,
        )
        result["verified_mic_support_seconds"] = round(
            max(verified_mic_support.values(), default=0.0),
            3,
        )
        verified_mic_candidate = _best_candidate(
            verified_mic_support,
            speech_seconds,
        )
        result["verified_mic_name"] = (
            verified_mic_candidate[0]
            if verified_mic_candidate is not None
            else None
        )
        result["camera_on_mic_support_seconds"] = round(
            max(camera_on_mic_support.values(), default=0.0),
            3,
        )
        camera_on_mic_candidate = _best_candidate(
            camera_on_mic_support,
            speech_seconds,
        )
        result["camera_on_mic_name"] = (
            camera_on_mic_candidate[0]
            if camera_on_mic_candidate is not None
            else None
        )
        talknet_ranked_names: list[str] = []
        if talknet_predictions is not None and speaker_timestamps is not None:
            frame_visual_evidence = rank_talknet_visual_candidates(
                turn,
                speaker_timestamps,
                talknet_predictions,
                timeline,
            )
            visual_evidence[index] = frame_visual_evidence
            result["talknet_visual_evidence"] = frame_visual_evidence
            if frame_visual_evidence["confident"] is True:
                visual_name = frame_visual_evidence["speaker_name"]
                talknet_ranked_names = frame_visual_evidence["ranked_names"]
            else:
                visual_name = "Unknown"
                frame_visual_evidence["reason"] = (
                    "Timestamped TalkNet evidence did not meet the existing "
                    "speech-coverage and dominance requirements."
                )
        highlight_candidate = _best_candidate(
            highlight_support,
            speech_seconds,
        )
        mic_candidate = _best_candidate(mic_support, speech_seconds)
        fallback_candidates = [
            (candidate[0], method)
            for candidate, method in (
                (highlight_candidate, "active_highlight_border"),
                (mic_candidate, "unique_mic_on_during_speech"),
            )
            if candidate is not None
        ]
        if visual_name != "Unknown":
            result["candidate_name"] = visual_name
            result["method"] = (
                "camera_on_talknet_ranked"
                if talknet_predictions is not None
                else "camera_on_visual_track"
            )
            if talknet_ranked_names:
                result["ranked_visual_candidate_names"] = talknet_ranked_names
            fallback_names = {
                name for name, _ in fallback_candidates
            }
            if fallback_names and fallback_names != {visual_name}:
                result["secondary_conflict"] = sorted(
                    fallback_names | {visual_name}
                )
            result["status"] = "TURN_MATCH"
            result["visual_evidence"] = visual_evidence[index]
        elif len({name for name, _ in fallback_candidates}) > 1:
            result["status"] = "AMBIGUOUS"
            result["candidate_names"] = sorted({
                name for name, _ in fallback_candidates
            })
            result["reason"] = (
                "Active-border and unique-microphone evidence disagreed."
            )
        elif fallback_candidates:
            result["candidate_name"] = fallback_candidates[0][0]
            result["method"] = "+".join(
                dict.fromkeys(method for _, method in fallback_candidates)
            )
            result["status"] = "TURN_MATCH"
        else:
            result["reason"] = "No unique named tile overlapped the spoken words."
        if (
            visual_name == "Unknown"
            and visual_evidence[index].get("name_unresolved") is True
        ):
            result["visual_evidence"] = visual_evidence[index]
        results.append(result)
    return results


def build_named_segments(
    diarization: dict[str, Any],
    timeline: dict[str, Any],
    speaker_timestamps: dict[str, Any] | None = None,
    allow_global_propagation: bool = True,
    talknet_predictions: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(timeline, dict) or not isinstance(timeline.get("tiles"), dict):
        raise ValueError("Mic-state timeline must contain a tiles object.")
    if speaker_timestamps is not None and not isinstance(speaker_timestamps, dict):
        raise ValueError("Speaker timestamps JSON must contain an object.")

    turn_evidence = _turn_candidates(
        diarization,
        timeline,
        speaker_timestamps,
        talknet_predictions,
    )
    evidence_by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in turn_evidence:
        if item.get("status") == "AMBIGUOUS":
            continue
        method = item.get("method") or ""
        candidate_name = item.get("candidate_name")
        if (
            isinstance(candidate_name, str)
            and candidate_name.strip()
            and (
                method in {
                    "camera_on_visual_track",
                    "camera_on_talknet_ranked",
                }
                or "unique_mic_on_during_speech" in method
            )
        ):
            candidate_names = {candidate_name.strip()}
        else:
            candidate_names = set()
            for candidate in item.get("mic_candidate_evidence", []):
                if (
                    not isinstance(candidate, dict)
                    or candidate.get("mic_on") is not True
                    or candidate.get("camera_on") is not False
                    or candidate.get("validated") is not True
                    or candidate.get("name_unresolved") is True
                    or _number(
                        candidate.get("speech_coverage") or 0.0,
                        "Microphone candidate speech coverage",
                    ) < 0.5
                ):
                    continue
                name = candidate.get("name")
                if (
                    isinstance(name, str)
                    and name.strip()
                    and name.strip().casefold() != "unknown"
                    and not name.strip().startswith("Tile_")
                    and not _is_truncated_name(name.strip())
                ):
                    candidate_names.add(name.strip())
        if candidate_names:
            evidence_by_speaker[item["speaker_id"]].append({
                "turn_id": item["turn_id"],
                "candidate_names": candidate_names,
            })

    speakers = {}
    for turn in diarization["turns"]:
        speaker_id = turn["speaker_id"]
        if speaker_id in speakers:
            continue
        observations = evidence_by_speaker.get(speaker_id, [])
        names = set().union(*(
            item["candidate_names"] for item in observations
        )) if observations else set()
        common_names = set(observations[0]["candidate_names"]) if observations else set()
        for item in observations[1:]:
            common_names.intersection_update(item["candidate_names"])
        if len(common_names) == 1 and len(observations) >= 2:
            speakers[speaker_id] = {
                "speaker_name": next(iter(common_names)),
                "status": "REPEATED_TURN_EVIDENCE",
                "supporting_turn_count": len(observations),
                "supporting_turn_ids": [
                    item["turn_id"] for item in observations
                ],
            }
        elif len(observations) >= 2 and not common_names:
            speakers[speaker_id] = {
                "speaker_name": None,
                "status": "CONFLICTING_TURN_EVIDENCE",
                "candidate_names": sorted(names),
                "supporting_turn_count": len(observations),
                "supporting_turn_ids": [
                    item["turn_id"] for item in observations
                ],
            }
        elif len(observations) >= 2 and len(common_names) > 1:
            speakers[speaker_id] = {
                "speaker_name": None,
                "status": "AMBIGUOUS_TURN_EVIDENCE",
                "candidate_names": sorted(common_names),
                "supporting_turn_count": len(observations),
                "supporting_turn_ids": [
                    item["turn_id"] for item in observations
                ],
            }
        elif observations and len(names) == 1:
            speakers[speaker_id] = {
                "speaker_name": None,
                "status": "SINGLE_TURN_EVIDENCE",
                "candidate_names": sorted(names),
                "supporting_turn_count": 1,
                "supporting_turn_ids": [
                    item["turn_id"] for item in observations
                ],
            }
        else:
            speakers[speaker_id] = {
                "speaker_name": None,
                "status": "UNKNOWN",
                "supporting_turn_count": 0,
            }

    evidence_by_turn = {
        item["turn_id"]: item
        for item in turn_evidence
    }
    named_segments = []
    for turn in diarization["turns"]:
        turn_evidence_item = evidence_by_turn[turn["turn_id"]]
        candidate_name = turn_evidence_item.get("candidate_name")
        turn_method = turn_evidence_item.get("method") or ""
        is_visual_match = (
            turn_method in {
                "camera_on_visual_track",
                "camera_on_talknet_ranked",
            }
        )
        candidate_only_mic_match = (
            not is_visual_match
            and isinstance(candidate_name, str)
            and candidate_name.strip()
            and (
                "unique_mic_on_during_speech" in turn_method
                or "active_highlight_border" in turn_method
            )
        )
        speaker_entry = speakers[turn["speaker_id"]]
        repeated_name = (
            speaker_entry["speaker_name"]
            if (
                allow_global_propagation
                and speaker_entry["status"] == "REPEATED_TURN_EVIDENCE"
            )
            else None
        )
        if is_visual_match:
            speaker_name = candidate_name
        elif speaker_entry["status"] == "CONFLICTING_TURN_EVIDENCE":
            speaker_name = "Unknown"
        elif candidate_name and repeated_name and candidate_name != repeated_name:
            speaker_name = "Unknown"
        elif candidate_only_mic_match:
            speaker_name = "Unknown"
        elif repeated_name:
            # Mic/candidate intersections alone are fallback evidence. Only
            # webcam-on visual matches may reuse a name at this intermediate
            # stage; voice identity is applied later by apply_voice_identity().
            speaker_name = repeated_name if is_visual_match else "Unknown"
        else:
            speaker_name = "Unknown"

        start = turn["start"]
        end = turn["end"]
        segment = {
            "start": start,
            "end": end,
            "start_time": format_timestamp(start),
            "end_time": format_timestamp(end),
            "speaker_id": str(turn["speaker_id"]),
            "speaker_name": speaker_name,
            "speaker_name_source": (
                "camera_on_talknet_ranked"
                if turn_method == "camera_on_talknet_ranked"
                else "camera_on_visual_track"
                if is_visual_match
                else "cross_time_mic_mapping"
                if repeated_name and speaker_name == repeated_name
                else "webcam_off_turn_evidence"
                if candidate_name
                else "unresolved"
            ),
            "text": turn["text"],
        }
        ranked_visual_names = turn_evidence_item.get(
            "ranked_visual_candidate_names"
        )
        if isinstance(ranked_visual_names, list) and ranked_visual_names:
            segment["talknet_candidate_names"] = ranked_visual_names
        if repeated_name and speaker_name == repeated_name:
            segment["cross_time_candidate_validation"] = {
                "method": "same_diarized_speaker_candidate_intersection",
                "resolved_name": repeated_name,
                "supporting_turn_ids": speaker_entry.get(
                    "supporting_turn_ids",
                    [],
                ),
                "candidate_names_by_turn": [
                    {
                        "turn_id": item["turn_id"],
                        "candidate_names": sorted(item["candidate_names"]),
                    }
                    for item in evidence_by_speaker[turn["speaker_id"]]
                ],
            }
        mic_candidates = turn_evidence_item["mic_candidate_evidence"]
        if mic_candidates:
            segment["speaker_name_candidates"] = [
                candidate["name"]
                for candidate in mic_candidates
            ]
            segment["candidate_source"] = (
                "webcam_off_unmuted_mic_during_speech"
            )
            segment["candidate_evidence"] = mic_candidates
        named_segments.append(segment)
        turn_evidence_item["speaker_name"] = speaker_name

    return named_segments, {
        "speakers": speakers,
        "turns": turn_evidence,
    }


def _verified_camera_names(
    mapping_evidence: dict[str, Any],
) -> dict[str, tuple[str, float, str]]:
    observations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in mapping_evidence.get("turns", []):
        method = item.get("method") or ""
        if method == "camera_on_talknet_ranked":
            observations[str(item["speaker_id"])].append(item)

    verified: dict[str, tuple[str, float, str]] = {}
    for speaker_id, items in observations.items():
        names = {
            str(item["candidate_name"])
            for item in items
            if isinstance(item.get("candidate_name"), str)
            and item["candidate_name"].strip()
        }
        if len(names) != 1:
            continue
        candidate_name = next(iter(names))
        qualified: list[tuple[float, str]] = []
        for item in items:
            visual = item.get("visual_evidence")
            if not isinstance(visual, dict) or visual.get("confident") is not True:
                continue
            coverage = _number(
                visual.get("speech_coverage", 0.0),
                "Visual speech coverage",
            )
            overlap_seconds = _number(
                visual.get("overlap_seconds", 0.0),
                "Visual overlap seconds",
            )
            dominance = visual.get("dominance_ratio")
            if dominance is not None and _number(
                dominance,
                "Visual dominance ratio",
            ) < 1.5:
                continue
            if coverage >= 0.9 and overlap_seconds >= 3.0:
                qualified.append((coverage, "verified_visual_match"))

        if qualified:
            confidence, source = max(qualified, key=lambda item: item[0])
            verified[speaker_id] = (candidate_name, confidence, source)
    return verified


def _profile_claim_conflicts(
    embeddings: dict[str, list[float]],
    verified_names: dict[str, tuple[str, float, str]],
    profiles: VoiceProfileStore,
) -> tuple[dict[str, Any], set[str]]:
    matches = {
        speaker_id: profiles.match(embedding, include_provisional=False)
        for speaker_id, embedding in embeddings.items()
    }
    claims: dict[str, list[str]] = defaultdict(list)
    for speaker_id, match in matches.items():
        if match.status != "matched" or match.speaker_name is None:
            continue
        verified = verified_names.get(speaker_id)
        if verified is not None and verified[0] != match.speaker_name:
            continue
        claims[match.speaker_name].append(speaker_id)

    conflicts: set[str] = set()
    for claimed_name, speaker_ids in claims.items():
        if len(speaker_ids) < 2:
            continue
        verified_claimants = [
            speaker_id
            for speaker_id in speaker_ids
            if verified_names.get(speaker_id, (None, 0.0, ""))[0]
            == claimed_name
        ]
        if len(verified_claimants) == 1:
            winner = verified_claimants[0]
        else:
            ranked = sorted(
                speaker_ids,
                key=lambda speaker_id: (
                    matches[speaker_id].similarity or 0.0
                ),
                reverse=True,
            )
            best_score = matches[ranked[0]].similarity or 0.0
            second_score = matches[ranked[1]].similarity or 0.0
            winner = (
                ranked[0]
                if best_score - second_score >= profiles.match_margin
                else None
            )
        conflicts.update(
            speaker_id
            for speaker_id in speaker_ids
            if speaker_id != winner
        )
        if winner is None:
            conflicts.update(speaker_ids)
    return matches, conflicts


def _provisional_voice_name(
    recording_id: Any,
    speaker_id: str,
) -> str:
    def safe_component(value: Any) -> str:
        if value is None or not str(value).strip():
            return "meeting"
        safe = "".join(
            character if character.isalnum() else "_"
            for character in str(value)
        ).strip("_")
        return safe[:40] or "meeting"

    recording_component = recording_id
    if isinstance(recording_id, str) and ("\\" in recording_id or "/" in recording_id):
        recording_component = hashlib.sha256(
            str(Path(recording_id).resolve()).casefold().encode("utf-8")
        ).hexdigest()[:12]
    return (
        f"Unconfirmed_{safe_component(recording_component)}_"
        f"{safe_component(speaker_id)}"
    )


def apply_voice_identity(
    named_segments: list[dict[str, Any]],
    mapping_evidence: dict[str, Any],
    diarization: dict[str, Any],
    embeddings: dict[str, list[float]],
    embedding_evidence: dict[str, dict[str, Any]],
    profiles: VoiceProfileStore,
    confirmed_speaker_names: dict[str, str] | None = None,
) -> None:
    if confirmed_speaker_names is None:
        confirmed_speaker_names = {}
    if not isinstance(confirmed_speaker_names, dict):
        raise ValueError("Confirmed speaker names must be an object.")
    verified_camera_names = _verified_camera_names(mapping_evidence)
    matches, profile_conflicts = _profile_claim_conflicts(
        embeddings,
        verified_camera_names,
        profiles,
    )
    evidence_by_speaker = {
        str(speaker_id): item
        for speaker_id, item in mapping_evidence["speakers"].items()
    }
    turn_evidence = {
        item["turn_id"]: item
        for item in mapping_evidence["turns"]
    }
    if any(not isinstance(speaker_id, str) for speaker_id in confirmed_speaker_names):
        raise ValueError("Confirmed speaker IDs must be strings.")
    unknown_confirmed_speakers = (
        set(confirmed_speaker_names) - set(evidence_by_speaker)
    )
    if unknown_confirmed_speakers:
        raise ValueError(
            "Confirmed speaker IDs are absent from this diarization: "
            + ", ".join(sorted(unknown_confirmed_speakers))
        )
    normalized_confirmations = {}
    for speaker_id, name in confirmed_speaker_names.items():
        if (
            not isinstance(speaker_id, str)
            or not isinstance(name, str)
            or not name.strip()
            or name == "Unknown"
            or name.startswith("Tile_")
        ):
            raise ValueError(
                f"Invalid confirmed participant name for {speaker_id}."
            )
        normalized_confirmations[speaker_id] = name.strip()
    confirmed_speaker_names = normalized_confirmations
    for speaker_id, details in embedding_evidence.items():
        speaker_evidence = evidence_by_speaker.get(speaker_id)
        if speaker_evidence is not None:
            speaker_evidence["voice_identity"] = {
                "status": details.get("status"),
                "matched_name": None,
                "speech_seconds": details.get("speech_seconds"),
                "embedding_chunks": details.get("embedding_chunks"),
            }

    segment_indexes_by_speaker: dict[str, list[int]] = defaultdict(list)
    for index, turn in enumerate(diarization["turns"]):
        segment_indexes_by_speaker[str(turn["speaker_id"])].append(index)

    def set_speaker_identity(
        speaker_id: str,
        name: str,
        identity_status: str,
    ) -> None:
        speaker_evidence = evidence_by_speaker.get(speaker_id)
        if speaker_evidence is not None:
            speaker_evidence["speaker_name"] = (
                None if name == "Unknown" else name
            )
            speaker_evidence["status"] = identity_status.upper()
        for index in segment_indexes_by_speaker.get(speaker_id, []):
            turn = diarization["turns"][index]
            item = turn_evidence[turn["turn_id"]]
            assigned_name = "Unknown" if turn.get("overlap") else name
            named_segments[index]["speaker_name"] = assigned_name
            named_segments[index]["identity_status"] = (
                "ambiguous"
                if turn.get("overlap")
                else identity_status
            )
            item["speaker_name"] = assigned_name
            item["voice_identity_status"] = named_segments[index][
                "identity_status"
            ]

    for speaker_id, embedding in embeddings.items():
        match = matches[speaker_id]
        verified = verified_camera_names.get(speaker_id)
        confirmed_name = confirmed_speaker_names.get(speaker_id)
        visual_names = {
            str(item.get("candidate_name"))
            for item in mapping_evidence["turns"]
            if str(item.get("speaker_id")) == speaker_id
            and item.get("method") == "camera_on_talknet_ranked"
            and item.get("candidate_name")
        }
        voice_name = None
        voice_source = None
        if confirmed_name is not None:
            voice_name = confirmed_name
            if speaker_id in profile_conflicts:
                voice_source = "user_confirmed_profile_claim_conflict"
            elif (
                match.status == "matched"
                and match.speaker_name != confirmed_name
            ):
                voice_source = "user_confirmed_profile_match_conflict"
            else:
                profiles.enroll_verified(
                    confirmed_name,
                    embedding,
                    source="user_confirmed",
                    confidence=1.0,
                )
                voice_source = "user_confirmed_voice_profile"
        elif match.status == "matched" and speaker_id not in profile_conflicts:
            voice_name = match.speaker_name
            voice_source = "matched_persistent_voice_profile"
            if (
                verified is not None
                and verified[0] == voice_name
                and match.speaker_name is not None
            ):
                profiles.enroll_verified(
                    voice_name,
                    embedding,
                    source=verified[2],
                    confidence=verified[1],
                )
        elif verified is not None and speaker_id not in profile_conflicts:
            voice_name = verified[0]
            voice_source = verified[2]
            if match.status in ("no_profiles", "below_threshold"):
                profiles.enroll_verified(
                    voice_name,
                    embedding,
                    source=verified[2],
                    confidence=verified[1],
                )

        if (
            confirmed_name is None
            and voice_name
            and verified is not None
            and verified[0] != voice_name
        ):
            voice_source = "camera_voice_profile_conflict"
            voice_name = None
        if (
            confirmed_name is None
            and voice_name
            and visual_names
            and visual_names != {voice_name}
        ):
            voice_source = "camera_voice_profile_conflict"
            voice_name = None

        speaker_evidence = evidence_by_speaker.get(speaker_id)
        if speaker_evidence is not None:
            speaker_evidence["voice_identity"] = {
                "status": voice_source or (
                    "profile_claimed_by_multiple_speakers"
                    if speaker_id in profile_conflicts
                    else match.status
                ),
                "matched_name": voice_name,
                "user_confirmed_name": confirmed_name,
                "profile_candidate": (
                    match.speaker_name or match.candidate_name
                ),
                "provisional_match_id": match.provisional_id,
                "profile_candidate_provisional_id": (
                    match.candidate_provisional_id
                ),
                "profile_match_status": match.status,
                "similarity": (
                    round(match.similarity, 4)
                    if match.similarity is not None
                    else None
                ),
                "margin": (
                    round(match.margin, 4)
                    if match.margin is not None
                    else None
                ),
                "speech_seconds": embedding_evidence.get(
                    speaker_id, {}
                ).get("speech_seconds"),
                "embedding_chunks": embedding_evidence.get(
                    speaker_id, {}
                ).get("embedding_chunks"),
            }
        if voice_name:
            set_speaker_identity(
                speaker_id,
                voice_name,
                voice_source or "voice_profile_match",
            )
        elif (
            match.status in ("no_profiles", "below_threshold")
            and verified is None
            and speaker_id not in profile_conflicts
        ):
            provisional_name = _provisional_voice_name(
                diarization.get("recording_id")
                or mapping_evidence.get("source_video"),
                speaker_id,
            )
            if provisional_name is None:
                raise ValueError(
                    "A provisional voice match has no provisional ID."
                )
            profiles.enroll_provisional(provisional_name, embedding)
            speaker_evidence = evidence_by_speaker.get(speaker_id)
            if speaker_evidence is not None:
                speaker_evidence["voice_identity"]["provisional_id"] = (
                    provisional_name
                )
            set_speaker_identity(
                speaker_id,
                "Unknown",
                "unconfirmed_voice",
            )
        else:
            set_speaker_identity(
                speaker_id,
                "Unknown",
                voice_source or (
                    "profile_claimed_by_multiple_speakers"
                    if speaker_id in profile_conflicts
                    else match.status
                ),
            )

    for speaker_id, details in embedding_evidence.items():
        if speaker_id in embeddings:
            continue
        verified = verified_camera_names.get(speaker_id)
        confirmed_name = confirmed_speaker_names.get(speaker_id)
        if confirmed_name is not None:
            speaker_evidence = evidence_by_speaker.get(speaker_id)
            if speaker_evidence is not None:
                speaker_evidence["voice_identity"] = {
                    "status": "user_confirmed_name_insufficient_voice",
                    "matched_name": confirmed_name,
                    "user_confirmed_name": confirmed_name,
                    "speech_seconds": details.get("speech_seconds"),
                    "embedding_chunks": details.get("embedding_chunks"),
                }
            set_speaker_identity(
                speaker_id,
                confirmed_name,
                "user_confirmed_name_insufficient_voice",
            )
        elif verified is not None:
            speaker_evidence = evidence_by_speaker.get(speaker_id)
            if speaker_evidence is not None:
                speaker_evidence["voice_identity"] = {
                    "status": "verified_meeting_match_not_enrolled",
                    "matched_name": verified[0],
                    "speech_seconds": details.get("speech_seconds"),
                    "embedding_chunks": details.get("embedding_chunks"),
                }
            set_speaker_identity(
                speaker_id,
                verified[0],
                "verified_meeting_match_not_enrolled_insufficient_voice",
            )
        else:
            set_speaker_identity(
                speaker_id,
                "Unknown",
                str(details.get("status") or "insufficient_voice"),
            )


def apply_voice_profile_matching_only(
    named_segments: list[dict[str, Any]],
    mapping_evidence: dict[str, Any],
    diarization: dict[str, Any],
    embeddings: dict[str, list[float]],
    profiles: VoiceProfileStore,
) -> None:
    """Apply only unambiguous existing named-profile matches.

    This mode is deliberately read-only: it never creates, promotes, or updates
    named or provisional profiles. It can propagate only persistent matches
    that belong unambiguously to one speaker ID.
    """
    matches = {
        speaker_id: profiles.match(embedding, include_provisional=False)
        for speaker_id, embedding in embeddings.items()
    }
    claimed_by: dict[str, list[str]] = defaultdict(list)
    for speaker_id, match in matches.items():
        if match.status == "matched" and match.speaker_name:
            claimed_by[match.speaker_name].append(speaker_id)

    speaker_ids_by_name: dict[str, set[str]] = {
        name: set(speaker_ids)
        for name, speaker_ids in claimed_by.items()
        if len(speaker_ids) == 1
    }
    evidence_by_speaker = {
        str(speaker_id): item
        for speaker_id, item in mapping_evidence["speakers"].items()
    }
    segment_indexes: dict[str, list[int]] = defaultdict(list)
    for index, turn in enumerate(diarization["turns"]):
        segment_indexes[str(turn["speaker_id"])].append(index)

    for name, speaker_ids in speaker_ids_by_name.items():
        for speaker_id in speaker_ids:
            match = matches[speaker_id]
            if match.status != "matched" or match.speaker_name != name:
                continue
            speaker_evidence = evidence_by_speaker.get(speaker_id)
            if speaker_evidence is not None:
                speaker_evidence["speaker_name"] = name
                speaker_evidence["status"] = "MATCHED_PERSISTENT_VOICE_PROFILE"
                speaker_evidence["voice_identity"] = {
                    "status": "matched_persistent_voice_profile",
                    "matched_name": name,
                    "profile_match_status": "matched",
                    "similarity": (
                        round(match.similarity, 4)
                        if match.similarity is not None
                        else None
                    ),
                    "margin": (
                        round(match.margin, 4)
                        if match.margin is not None
                        else None
                    ),
                    "enrollment_performed": False,
                }
            for index in segment_indexes.get(speaker_id, []):
                turn = diarization["turns"][index]
                if turn.get("overlap"):
                    continue
                named_segments[index]["speaker_name"] = name
                named_segments[index]["identity_status"] = (
                    "matched_persistent_voice_profile"
                )
                named_segments[index]["speaker_name_source"] = "voice_profile_match"
 

def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(value, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_confirmed_speaker_names(
    path: Path,
    diarization: dict[str, Any],
) -> dict[str, str]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Confirmed speaker-name JSON not found: {path}")
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid confirmed speaker-name JSON: {path}") from exc
    if not isinstance(content, dict):
        raise ValueError("Confirmed speaker-name JSON must contain an object.")

    known_speakers = {
        str(turn["speaker_id"])
        for turn in diarization.get("turns", [])
        if isinstance(turn, dict) and turn.get("speaker_id")
    }
    confirmed_names = {}
    for speaker_id, name in content.items():
        if speaker_id not in known_speakers:
            raise ValueError(
                f"Confirmed speaker ID is absent from this diarization: "
                f"{speaker_id}"
            )
        if (
            not isinstance(name, str)
            or not name.strip()
            or name == "Unknown"
            or name.startswith("Tile_")
        ):
            raise ValueError(
                f"Invalid confirmed participant name for {speaker_id}."
            )
        confirmed_names[speaker_id] = name.strip()
    return confirmed_names


def run(
    video_path: Path,
    transcript_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    output_path: Path | None = None,
    mic_state_path: Path | None = None,
    speaker_timestamps_path: Path | None = None,
    talknet_predictions_path: Path | None = None,
    fps: float = 2.0,
    max_windows: int | None = None,
    padding_seconds: float = 0.6,
    merge_gap_seconds: float = 0.8,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
    voice_identity: bool = False,
    voice_profiles_path: Path = DEFAULT_PROFILE_PATH,
    voice_model: str = DEFAULT_VOICE_MODEL,
    voice_match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    voice_match_margin: float = DEFAULT_MATCH_MARGIN,
    confirmed_speaker_names_path: Path | None = None,
    voice_match_only: bool = False,
) -> Path:
    video_path = Path(video_path).resolve()
    transcript_path = Path(transcript_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript JSON not found: {transcript_path}")
    if fps <= 0 or padding_seconds < 0 or merge_gap_seconds < 0:
        raise ValueError("FPS must be positive; padding and merge gap cannot be negative.")
    if not 0 < voice_match_threshold <= 1 or not 0 <= voice_match_margin <= 1:
        raise ValueError(
            "Voice match threshold must be in (0, 1] and margin in [0, 1]."
        )
    if max_windows is not None and max_windows < 1:
        raise ValueError("--max-windows must be at least one.")
    if start_seconds < 0:
        raise ValueError("--start-seconds cannot be negative.")
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("--duration-seconds must be greater than zero.")
    if voice_identity and voice_match_only:
        raise ValueError(
            "--voice-identity and --voice-match-only are mutually exclusive."
        )

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    if not isinstance(transcript, dict):
        raise ValueError("Transcript JSON must contain an object.")
    diarization = select_transcript_interval(
        normalize_transcript(transcript),
        start_seconds,
        duration_seconds,
    )
    confirmed_speaker_names = {}
    if confirmed_speaker_names_path is not None:
        if not voice_identity:
            raise ValueError(
                "--confirmed-speaker-names-json requires --voice-identity."
            )
        confirmed_speaker_names = _load_confirmed_speaker_names(
            confirmed_speaker_names_path,
            diarization,
        )
    speaker_timestamps = None
    if speaker_timestamps_path is not None:
        speaker_timestamps_path = Path(speaker_timestamps_path).resolve()
        if not speaker_timestamps_path.is_file():
            raise FileNotFoundError(
                f"Speaker timestamps JSON not found: {speaker_timestamps_path}"
            )
        speaker_timestamps = json.loads(
            speaker_timestamps_path.read_text(encoding="utf-8")
        )
        if not isinstance(speaker_timestamps, dict):
            raise ValueError("Speaker timestamps JSON must contain an object.")
        if voice_identity:
            timestamps_video = speaker_timestamps.get("video")
            if (
                not isinstance(timestamps_video, str)
                or Path(timestamps_video).resolve() != video_path
            ):
                raise ValueError(
                    "Voice enrollment requires camera-on timestamps generated "
                    "from the requested video."
                )
    talknet_predictions = None
    if talknet_predictions_path is not None:
        if speaker_timestamps is None:
            raise ValueError(
                "TalkNet frame predictions require --speaker-timestamps-json."
            )
        talknet_predictions_path = Path(talknet_predictions_path).resolve()
        if not talknet_predictions_path.is_file():
            raise FileNotFoundError(
                f"TalkNet predictions JSON not found: {talknet_predictions_path}"
            )
        talknet_predictions = json.loads(
            talknet_predictions_path.read_text(encoding="utf-8")
        )
        if not isinstance(talknet_predictions, dict):
            raise ValueError("TalkNet predictions JSON must contain an object.")
        prediction_video = talknet_predictions.get("video")
        timestamps_video = speaker_timestamps.get("video")
        if (
            not isinstance(prediction_video, str)
            or Path(prediction_video).resolve() != video_path
            or not isinstance(timestamps_video, str)
            or Path(timestamps_video).resolve() != video_path
        ):
            raise ValueError(
                "TalkNet predictions and named intervals must both be "
                "generated from the requested source video."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    diarization_path = output_dir / "diarization.json"
    timeline_path = output_dir / "mic_state_timeline.json"
    _write_json_atomic(diarization_path, diarization)

    if mic_state_path is None:
        timeline = process_video(
            video_path,
            diarization_path,
            output_path=timeline_path,
            fps=fps,
            max_windows=max_windows,
            padding_seconds=padding_seconds,
            merge_gap_seconds=merge_gap_seconds,
            diagnostics_dir=output_dir / "diagnostics",
        )
    else:
        mic_state_path = Path(mic_state_path).resolve()
        if not mic_state_path.is_file():
            raise FileNotFoundError(
                f"Mic-state timeline JSON not found: {mic_state_path}"
            )
        timeline = json.loads(mic_state_path.read_text(encoding="utf-8"))
        if not isinstance(timeline, dict):
            raise ValueError("Mic-state timeline JSON must contain an object.")
        timeline_video = timeline.get("video")
        if not isinstance(timeline_video, str) or Path(timeline_video).resolve() != video_path:
            raise ValueError(
                "Mic-state timeline was not generated from the requested video."
            )
        _write_json_atomic(timeline_path, timeline)

    named_segments, mapping_evidence = build_named_segments(
        diarization,
        timeline,
        speaker_timestamps,
        allow_global_propagation=max_windows is None,
        talknet_predictions=talknet_predictions,
    )
    mapping_evidence["analysis_scope"] = {
        "partial": max_windows is not None,
        "windows_processed": len(timeline.get("speech_windows", [])),
    }
    mapping_evidence["source_video"] = str(video_path)
    if talknet_predictions_path is not None:
        mapping_evidence["talknet_predictions_file"] = str(
            talknet_predictions_path
        )
        mapping_evidence["talknet_visual_mapping_policy"] = (
            "Compare raw scores within each prediction timestamp and use a "
            "tile/name association only at its exact observed timestamp."
        )
    if voice_identity:
        speech_windows = timeline.get("speech_windows")
        if not isinstance(speech_windows, list) or not speech_windows:
            raise ValueError(
                "Voice identity requires the processed speech_windows in the "
                "mic-state timeline so it does not analyze unobserved audio."
            )
        profiles = VoiceProfileStore(
            path=Path(voice_profiles_path).resolve(),
            model_id=voice_model,
            match_threshold=voice_match_threshold,
            match_margin=voice_match_margin,
        )
        embeddings, embedding_evidence = compute_speaker_embeddings(
            video_path,
            diarization,
            windows=speech_windows,
            model_id=voice_model,
        )
        apply_voice_identity(
            named_segments,
            mapping_evidence,
            diarization,
            embeddings,
            embedding_evidence,
            profiles,
            confirmed_speaker_names,
        )
        mapping_evidence["voice_identity"] = {
            "model_id": voice_model,
            "profile_path": str(profiles.path),
            "profiles_are_local_embeddings_only": True,
            "confirmed_speaker_names": confirmed_speaker_names,
            "speakers": embedding_evidence,
        }
    if voice_match_only:
        profiles = VoiceProfileStore(
            path=Path(voice_profiles_path).resolve(),
            model_id=voice_model,
            match_threshold=voice_match_threshold,
            match_margin=voice_match_margin,
        )
        speech_windows = timeline.get("speech_windows")
        if not isinstance(speech_windows, list) or not speech_windows:
            raise ValueError(
                "Voice matching requires processed speech_windows in the "
                "mic-state timeline."
            )
        embeddings, embedding_evidence = compute_speaker_embeddings(
            video_path,
            diarization,
            windows=speech_windows,
            model_id=voice_model,
        )
        apply_voice_profile_matching_only(
            named_segments,
            mapping_evidence,
            diarization,
            embeddings,
            profiles,
        )
        mapping_evidence["voice_identity"] = {
            "model_id": voice_model,
            "profile_path": str(profiles.path),
            "profiles_are_local_embeddings_only": True,
            "mode": "match_only",
            "enrollment_performed": False,
            "speakers": embedding_evidence,
        }
    result_path = (
        Path(output_path).resolve()
        if output_path is not None
        else output_dir / "diarization_named.json"
    )
    _write_json_atomic(result_path, named_segments)
    evidence_path = result_path.with_name("speaker_name_mapping_evidence.json")
    _write_json_atomic(evidence_path, mapping_evidence)

    named_count = sum(
        segment["speaker_name"] != "Unknown"
        for segment in named_segments
    )
    confirmed_statuses = {
        "matched_persistent_voice_profile",
        "user_confirmed_voice_profile",
        "user_confirmed_name_insufficient_voice",
        "user_confirmed_profile_claim_conflict",
        "user_confirmed_profile_match_conflict",
    }
    confirmed_count = sum(
        segment["speaker_name"] != "Unknown"
        and segment.get("identity_status") in confirmed_statuses
        for segment in named_segments
    )
    temporary_count = sum(
        segment.get("identity_status") == "verified_meeting_match_not_enrolled"
        for segment in named_segments
    )
    print(f"Mic-state timeline: {timeline_path}")
    print(f"Named segments: {result_path}")
    print(f"Mapping evidence: {evidence_path}")
    print(
        f"Speech windows analyzed: "
        f"{len(timeline.get('speech_windows', []))}"
    )
    if max_windows is not None:
        print(
            "Partial-window run: names are not propagated to turns outside "
            "the directly observed evidence."
        )
    if voice_identity:
        print(
            f"Confirmed names: {confirmed_count}; temporary meeting names: "
            f"{temporary_count}; Unknown turns: "
            f"{len(named_segments) - confirmed_count - temporary_count}."
        )
    else:
        print(
            f"Named {named_count} of {len(named_segments)} turns; "
            f"{len(named_segments) - named_count} remain Unknown."
        )
    if voice_identity:
        print(f"Local voice profiles: {Path(voice_profiles_path).resolve()}")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Map diarized speech with timestamped TalkNet visual evidence and "
            "retain webcam-OFF mic evidence only as unresolved candidates."
        )
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--transcript-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--mic-state-json", type=Path)
    parser.add_argument(
        "--speaker-timestamps-json",
        type=Path,
        help="Optional camera-on TalkNet name intervals to retain existing matches.",
    )
    parser.add_argument(
        "--talknet-predictions-json",
        type=Path,
        help=(
            "Optional frame-level TalkNet scores for timestamp-matched "
            "visual participant ranking."
        ),
    )
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--padding-seconds", type=float, default=0.6)
    parser.add_argument("--merge-gap-seconds", type=float, default=0.8)
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Start of the source-video interval to analyze (default: 0).",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        help="Analyze only this many seconds from --start-seconds.",
    )
    parser.add_argument(
        "--voice-identity",
        action="store_true",
        help=(
            "Enable voice matching and provisional enrollment. Named profile "
            "enrollment requires TalkNet-confirmed visual evidence or explicit "
            "user confirmation."
        ),
    )
    parser.add_argument(
        "--voice-match-only",
        action="store_true",
        help=(
            "Match only existing verified voice profiles. Do not create or "
            "update named or provisional profiles."
        ),
    )
    parser.add_argument(
        "--voice-profiles-json",
        type=Path,
        default=DEFAULT_PROFILE_PATH,
        help="Local embedding registry (default: diarization/voice_profiles.local.json).",
    )
    parser.add_argument(
        "--confirmed-speaker-names-json",
        type=Path,
        help=(
            "Optional JSON object mapping confirmed speaker IDs to participant "
            "names, for example {\"<speaker-id>\": \"<participant-name>\"}. "
            "Requires --voice-identity."
        ),
    )
    parser.add_argument(
        "--voice-model",
        default=DEFAULT_VOICE_MODEL,
        help=(
            "Pyannote speaker-embedding model ID "
            f"(default: {DEFAULT_VOICE_MODEL})."
        ),
    )
    parser.add_argument(
        "--voice-match-threshold",
        type=float,
        default=DEFAULT_MATCH_THRESHOLD,
        help=(
            "Minimum cosine similarity for a profile match "
            f"(default: {DEFAULT_MATCH_THRESHOLD:.2f})."
        ),
    )
    parser.add_argument(
        "--voice-match-margin",
        type=float,
        default=DEFAULT_MATCH_MARGIN,
        help=(
            "Minimum lead over the second-best profile "
            f"(default: {DEFAULT_MATCH_MARGIN:.2f})."
        ),
    )
    args = parser.parse_args()
    try:
        run(
            video_path=args.video,
            transcript_path=args.transcript_json,
            output_dir=args.output_dir,
            output_path=args.output_json,
            mic_state_path=args.mic_state_json,
            speaker_timestamps_path=args.speaker_timestamps_json,
            talknet_predictions_path=args.talknet_predictions_json,
            fps=args.fps,
            max_windows=args.max_windows,
            padding_seconds=args.padding_seconds,
            merge_gap_seconds=args.merge_gap_seconds,
            start_seconds=args.start_seconds,
            duration_seconds=args.duration_seconds,
            voice_identity=args.voice_identity,
            voice_profiles_path=args.voice_profiles_json,
            voice_model=args.voice_model,
            voice_match_threshold=args.voice_match_threshold,
            voice_match_margin=args.voice_match_margin,
            confirmed_speaker_names_path=args.confirmed_speaker_names_json,
            voice_match_only=args.voice_match_only,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
