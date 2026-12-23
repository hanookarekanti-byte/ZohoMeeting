from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

DIARIZATION_DIR = Path(__file__).resolve().parent
DIARIZATION_PATH = DIARIZATION_DIR / "diarization.json"
SPEAKER_TIMESTAMPS_PATH = DIARIZATION_DIR / "speaker_timestamps.json"
OUTPUT_PATH = DIARIZATION_DIR / "diarization_named.json"


def merge_ranges(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ranges:
        return []

    merged: list[tuple[float, float]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
    return merged


def intersection_seconds(
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
) -> float:
    left_ranges = merge_ranges(left)
    right_ranges = merge_ranges(right)
    left_index = 0
    right_index = 0
    overlap = 0.0

    while left_index < len(left_ranges) and right_index < len(right_ranges):
        left_start, left_end = left_ranges[left_index]
        right_start, right_end = right_ranges[right_index]
        overlap += max(0.0, min(left_end, right_end) - max(left_start, right_start))

        if left_end <= right_end:
            left_index += 1
        else:
            right_index += 1

    return overlap


def infer_speaker_names(
    diarization: dict[str, Any],
    speaker_timestamps: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    turns = diarization.get("turns")
    intervals = speaker_timestamps.get("speaker_intervals")
    if not isinstance(turns, list) or not isinstance(intervals, list):
        raise ValueError("Input JSONs must contain turns and speaker_intervals lists.")

    visual_ranges: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for interval in intervals:
        name = interval.get("speaker_name")
        if not isinstance(name, str) or not name.strip():
            continue
        start = float(interval["start"])
        end = float(interval["end"])
        if end <= start:
            raise ValueError("Visual interval end times must be greater than start times.")
        visual_ranges[name].append({
            "start": start,
            "end": end,
            "mean_raw_score": interval.get("mean_raw_score"),
            "max_raw_score": interval.get("max_raw_score"),
            "raw_score_available": interval.get("raw_score_available"),
            "raw_score_competing": interval.get("raw_score_competing"),
            "raw_score_semantics": interval.get("raw_score_semantics"),
        })

    turn_names: list[str] = []
    evidence: list[dict[str, Any]] = []
    for turn in turns:
        speaker_id = turn.get("speaker_id")
        if not isinstance(speaker_id, str) or not speaker_id:
            raise ValueError("Every diarization turn must have a speaker_id.")
        words = turn.get("words")
        if not isinstance(words, list) or not words:
            raise ValueError(f"{turn.get('turn_id', speaker_id)} has no aligned words.")
        speech_ranges: list[tuple[float, float]] = []
        for word in words:
            word_speaker_id = word.get("speaker_id", speaker_id)
            if word_speaker_id != speaker_id:
                raise ValueError(
                    f"Word speaker {word_speaker_id} differs from turn speaker {speaker_id}."
                )
            start = float(word["start"])
            end = float(word["end"])
            if end <= start:
                raise ValueError("Word end times must be greater than start times.")
            speech_ranges.append((start, end))

        speech_ranges = merge_ranges(speech_ranges)
        speech_seconds = sum(end - start for start, end in speech_ranges)
        candidate_scores = {
            name: intersection_seconds(
                speech_ranges,
                [(item["start"], item["end"]) for item in name_ranges],
            )
            for name, name_ranges in visual_ranges.items()
        }
        ranked = sorted(
            candidate_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        best_name = ranked[0][0] if ranked else "Unknown"
        best_score = ranked[0][1] if ranked else 0.0
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        coverage = best_score / speech_seconds if speech_seconds else 0.0
        dominance = best_score / second_score if second_score else float("inf")
        best_intervals = visual_ranges.get(best_name, [])
        overlapping_intervals = [
            item
            for item in best_intervals
            if any(
                max(speech_start, float(item["start"]))
                < min(speech_end, float(item["end"]))
                for speech_start, speech_end in speech_ranges
            )
        ]
        raw_scores = [
            float(item["mean_raw_score"])
            for item in overlapping_intervals
            if isinstance(item.get("mean_raw_score"), (int, float))
        ]
        max_raw_scores = [
            float(item["max_raw_score"])
            for item in overlapping_intervals
            if isinstance(item.get("max_raw_score"), (int, float))
        ]
        raw_score_available = bool(raw_scores and max_raw_scores)
        raw_score_positive = bool(
            raw_score_available
            and max(max_raw_scores) > 0
            and max(raw_scores) > 0
        )
        raw_score_competing = any(
            item.get("raw_score_competing") is True
            for item in overlapping_intervals
        )
        confident = (
            best_score > 0.0
            and best_score > second_score
            and coverage >= 0.5
            and raw_score_available
            and raw_score_positive
            and not raw_score_competing
            and (
                dominance == float("inf")
                or dominance >= 1.5
            )
        )

        speaker_name = best_name if confident else "Unknown"
        turn_names.append(speaker_name)
        evidence.append({
            "turn_id": turn.get("turn_id"),
            "speaker_id": speaker_id,
            "speaker_name": speaker_name,
            "overlap_seconds": round(best_score, 3),
            "speech_coverage": round(coverage, 3),
            "raw_score_available": raw_score_available,
            "raw_score_positive": raw_score_positive,
            "mean_raw_score": (
                round(max(raw_scores), 3)
                if raw_scores
                else None
            ),
            "max_raw_score": (
                round(max(max_raw_scores), 3)
                if max_raw_scores
                else None
            ),
            "raw_score_competing": raw_score_competing,
            "dominance_ratio": (
                round(dominance, 3) if dominance != float("inf") else None
            ),
            "confident": confident,
        })

    return turn_names, evidence


def build_named_segments(
    diarization: dict[str, Any],
    turn_names: list[str],
) -> list[dict[str, Any]]:
    turns = diarization["turns"]
    if len(turn_names) != len(turns):
        raise ValueError("Every diarization turn must have exactly one inferred name.")

    named_segments: list[dict[str, Any]] = []
    for turn, speaker_name in zip(turns, turn_names):
        start = round(float(turn["start"]), 3)
        end = round(float(turn["end"]), 3)
        segment: dict[str, Any] = {
            "start": start,
            "end": end,
            "speaker_name": speaker_name,
            "text": str(turn["text"]),
        }
        named_segments.append(segment)
    return named_segments


def generate(
    diarization_path: Path = DIARIZATION_PATH,
    speaker_timestamps_path: Path = SPEAKER_TIMESTAMPS_PATH,
    output_path: Path = OUTPUT_PATH,
) -> list[dict[str, Any]]:
    for path in (diarization_path, speaker_timestamps_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input JSON not found: {path}")

    diarization = json.loads(diarization_path.read_text(encoding="utf-8"))
    speaker_timestamps = json.loads(
        speaker_timestamps_path.read_text(encoding="utf-8")
    )
    turn_names, evidence = infer_speaker_names(diarization, speaker_timestamps)
    named_segments = build_named_segments(diarization, turn_names)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(named_segments, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for result in evidence:
        turn_label = result["turn_id"] or result["speaker_id"]
        print(
            f"{turn_label} -> {result['speaker_name']} "
            f"(overlap {result['overlap_seconds']:.2f}s, "
            f"coverage {result['speech_coverage']:.0%}, "
            f"confident={result['confident']})"
        )
    print(f"Named diarization: {output_path}")
    return named_segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Join audio diarization turns to OCR-named TalkNet intervals."
    )
    parser.add_argument("--diarization-json", type=Path, default=DIARIZATION_PATH)
    parser.add_argument(
        "--speaker-timestamps-json",
        type=Path,
        default=SPEAKER_TIMESTAMPS_PATH,
    )
    parser.add_argument("--output-json", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    generate(
        diarization_path=args.diarization_json,
        speaker_timestamps_path=args.speaker_timestamps_json,
        output_path=args.output_json,
    )


if __name__ == "__main__":
    main()
