from __future__ import annotations

from collections import defaultdict
from typing import Any


def assess_speaker_turn(
    turn: dict[str, Any],
    motion_observations: list[dict[str, Any]],
    audio_to_video_offset_seconds: float | None,
    minimum_observations: int = 3,
) -> dict[str, Any]:
    turn_id = str(turn.get("turn_id") or "")
    speaker_id = str(turn.get("speaker_id") or "UNKNOWN")
    start = float(turn.get("start", 0.0))
    end = float(turn.get("end", start))
    if turn.get("overlap"):
        return {
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "status": "AMBIGUOUS",
            "candidate_track_id": None,
            "track_scores": {},
            "confidence": None,
            "reason": "Pyannote marked this turn as overlapping.",
        }
    if audio_to_video_offset_seconds is None:
        return {
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "status": "UNAVAILABLE",
            "candidate_track_id": None,
            "track_scores": {},
            "confidence": None,
            "reason": "Audio/video offset is unknown.",
        }

    video_start = start - audio_to_video_offset_seconds
    video_end = end - audio_to_video_offset_seconds
    scores: dict[str, list[float]] = defaultdict(list)
    for observation in motion_observations:
        timestamp = float(observation.get("timestamp", -1))
        if not video_start <= timestamp <= video_end:
            continue
        score = observation.get("normalized_motion_per_second")
        track_id = observation.get("track_id")
        if track_id and score is not None:
            scores[str(track_id)].append(float(score))

    eligible = {
        track_id: values
        for track_id, values in scores.items()
        if len(values) >= minimum_observations
    }
    if not eligible:
        return {
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "status": "UNAVAILABLE",
            "candidate_track_id": None,
            "track_scores": {
                track_id: {"mean_motion": sum(values) / len(values), "samples": len(values)}
                for track_id, values in scores.items()
            },
            "confidence": None,
            "reason": "Insufficient repeated mouth-motion observations in the turn.",
        }

    ranked = sorted(
        (
            (sum(values) / len(values), track_id, len(values))
            for track_id, values in eligible.items()
        ),
        reverse=True,
    )
    best_score, best_track, best_samples = ranked[0]
    competing_score = ranked[1][0] if len(ranked) > 1 else None
    status = "CANDIDATE"
    reason = "Mouth motion overlaps Pyannote speech time; this is not identity proof."
    if best_score <= 0 or (
        competing_score is not None
        and abs(best_score - competing_score) <= max(best_score, competing_score) * 0.05
    ):
        status = "AMBIGUOUS"
        reason = "No unique mouth-motion candidate can be distinguished."

    return {
        "turn_id": turn_id,
        "speaker_id": speaker_id,
        "status": status,
        "candidate_track_id": best_track if status == "CANDIDATE" else None,
        "track_scores": {
            track_id: {
                "mean_motion": sum(values) / len(values),
                "samples": len(values),
            }
            for track_id, values in scores.items()
        },
        "candidate_samples": best_samples,
        "confidence": None,
        "reason": reason,
        "evidence_source": ["pyannote_turn_timing", "optical_flow_mouth_region"],
    }
