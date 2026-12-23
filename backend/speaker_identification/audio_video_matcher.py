from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .active_speaker_detector import assess_speaker_turn


def match_turns_to_tracks(
    turns: list[dict[str, Any]],
    motion_observations: list[dict[str, Any]],
    audio_video_offset_seconds: float | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    matches = [
        assess_speaker_turn(
            turn,
            motion_observations,
            audio_video_offset_seconds,
        )
        for turn in turns
    ]
    tracks_by_speaker: dict[str, Counter[str]] = defaultdict(Counter)
    for match in matches:
        track_id = match.get("candidate_track_id")
        if track_id:
            tracks_by_speaker[str(match["speaker_id"])][str(track_id)] += 1

    candidates = {}
    for speaker_id, counts in tracks_by_speaker.items():
        ranked = counts.most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            candidates[speaker_id] = {
                "candidate_track_id": ranked[0][0],
                "supporting_turn_count": ranked[0][1],
                "competing_track_count": ranked[1][1] if len(ranked) > 1 else 0,
                "verification_status": "UNVERIFIED",
            }
        else:
            candidates[speaker_id] = {
                "candidate_track_id": None,
                "supporting_turn_count": ranked[0][1],
                "competing_track_count": ranked[1][1],
                "verification_status": "UNKNOWN",
            }
    return matches, candidates
