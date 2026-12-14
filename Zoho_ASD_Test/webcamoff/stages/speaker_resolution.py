import re
from collections import defaultdict

MIC_CONFIDENCE_THRESHOLD = 0.9


def _overlap(first, second):
    return first["start"] < second["end"] and second["start"] < first["end"]


def _normalise_name(name):
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def resolve_segments(segments, observations):
    """Resolve diarized turns from time-aligned participant mic observations."""
    observations = sorted(observations, key=lambda item: item["timestamp"])
    turns = []

    for index, segment in enumerate(segments):
        start = float(segment["start"])
        end = float(segment["end"])
        speaker_id = str(segment["speaker_id"])
        matching = [
            item for item in observations
            if start <= item["timestamp"] <= end
        ]

        unmuted_observed = set()
        muted = set()
        unmuted_observation_counts = defaultdict(int)
        muted_observation_counts = defaultdict(int)
        layout_prominence_votes = defaultdict(int)
        for item in matching:
            for participant in item["participants"]:
                name = participant["name"]
                mic_confidence = participant.get("mic_confidence", 1.0)
                if mic_confidence < MIC_CONFIDENCE_THRESHOLD:
                    continue
                if participant["mic_state"] == "unmuted":
                    unmuted_observed.add(name)
                    unmuted_observation_counts[name] += 1
                elif participant["mic_state"] == "muted":
                    muted.add(name)
                    muted_observation_counts[name] += 1
            layout_cue = item.get("layout_cue", {})
            prominent_name = layout_cue.get("candidate_name")
            if (
                prominent_name
                and layout_cue.get("confidence", 0.0) >= 0.5
                and any(
                    participant["name"] == prominent_name
                    and participant["mic_state"] == "unmuted"
                    and participant.get("mic_confidence", 1.0)
                    >= MIC_CONFIDENCE_THRESHOLD
                    for participant in item["participants"]
                )
            ):
                layout_prominence_votes[prominent_name] += 1

        candidates = unmuted_observed - muted
        layout_resolution = None
        if len(candidates) > 1 and len(layout_prominence_votes) == 1:
            prominent_name, vote_count = next(
                iter(layout_prominence_votes.items())
            )
            if (
                vote_count >= 2
                and prominent_name in candidates
                and prominent_name not in muted
            ):
                layout_resolution = prominent_name

        turns.append({
            "index": index,
            "start": start,
            "end": end,
            "speaker_id": speaker_id,
            "candidates": sorted(candidates),
            "unmuted_observed_names": sorted(unmuted_observed),
            "candidate_observation_counts": dict(
                sorted(unmuted_observation_counts.items())
            ),
            "conflicting_mic_state_names": sorted(unmuted_observed & muted),
            "muted_names": sorted(muted),
            "muted_observation_counts": dict(
                sorted(muted_observation_counts.items())
            ),
            "observation_times": [item["timestamp"] for item in matching],
            "layout_prominence_votes": dict(sorted(layout_prominence_votes.items())),
            "layout_resolution": layout_resolution,
            "anchor": None,
            "speaker_name": [],
            "fallback_reason": None,
        })

    by_speaker = defaultdict(list)
    for turn in turns:
        by_speaker[turn["speaker_id"]].append(turn)

    anchors = {}
    anchor_turns = {}
    speaker_conflicts = {}
    for speaker_id, speaker_turns in by_speaker.items():
        unique_turns = [
            turn for turn in speaker_turns
            if len(turn["candidates"]) == 1
        ]
        unique_names = {
            turn["candidates"][0] for turn in unique_turns
        }
        negative_names = {
            name for turn in speaker_turns for name in turn["muted_names"]
        }

        if len(unique_names) == 1:
            name = next(iter(unique_names))
            if name in negative_names:
                speaker_conflicts[speaker_id] = (
                    "unique_mic_anchor_conflicts_with_muted_evidence"
                )
            else:
                anchors[speaker_id] = name
                anchor_turns[speaker_id] = [
                    {
                        "start": turn["start"],
                        "end": turn["end"],
                        "candidate": name,
                    }
                    for turn in unique_turns
                    if turn["candidates"] == [name]
                ]
        elif len(unique_names) > 1:
            speaker_conflicts[speaker_id] = "conflicting_unique_mic_anchors"

    narrowing_steps = []
    for speaker_id, speaker_turns in by_speaker.items():
        if speaker_id in anchors or speaker_id in speaker_conflicts:
            continue
        has_non_overlapping_evidence = True
        for other_id in anchors:
            if any(
                _overlap(first, second)
                for first in speaker_turns
                for second in by_speaker[other_id]
            ):
                has_non_overlapping_evidence = False
                break
        if not has_non_overlapping_evidence:
            continue

        muted_names = {
            name for turn in speaker_turns for name in turn["muted_names"]
        }
        candidates = {
            name
            for turn in speaker_turns
            for name in turn["candidates"]
        } - muted_names
        excluded = candidates.intersection(anchors.values())
        narrowed = candidates - excluded
        if excluded and len(narrowed) == 1:
            name = next(iter(narrowed))
            anchors[speaker_id] = name
            anchor_turns[speaker_id] = []
            narrowing_steps.append({
                "speaker_id": speaker_id,
                "removed_anchored_names": sorted(excluded),
                "resolved_name": name,
                "reason": "distinct_non_overlapping_speaker_id",
            })

    output = []
    for turn in turns:
        speaker_id = turn["speaker_id"]
        anchor = anchors.get(speaker_id)
        turn["anchor"] = anchor

        if speaker_id in speaker_conflicts:
            if turn["layout_resolution"]:
                names = [turn["layout_resolution"]]
                reason = "layout_prominence_tiebreaker"
            else:
                names = turn["candidates"]
                reason = speaker_conflicts[speaker_id]
        elif anchor is not None:
            if anchor in turn["muted_names"]:
                if turn["layout_resolution"]:
                    names = [turn["layout_resolution"]]
                    reason = "layout_prominence_tiebreaker"
                else:
                    names = turn["candidates"]
                    reason = "anchor_conflicts_with_turn_muted_evidence"
            else:
                names = [anchor]
                reason = "resolved"
        elif len(turn["candidates"]) == 1:
            names = turn["candidates"]
            reason = "resolved"
        elif turn["layout_resolution"]:
            names = [turn["layout_resolution"]]
            reason = "layout_prominence_tiebreaker"
        else:
            names = turn["candidates"]
            reason = "unmuted_fallback" if names else "no_confident_unmuted_mics"

        turn["speaker_name"] = names
        turn["fallback_reason"] = reason
        segment = segments[turn["index"]]
        output.append({
            "start": segment["start"],
            "end": segment["end"],
            "speaker_name": names,
            "text": segment["text"],
        })

    diagnostics = {
        "turns": [
            {
                "start": turn["start"],
                "end": turn["end"],
                "speaker_id": turn["speaker_id"],
                "unmuted_candidates": turn["candidates"],
                "unmuted_observed_names": turn["unmuted_observed_names"],
                "candidate_observation_counts": (
                    turn["candidate_observation_counts"]
                ),
                "conflicting_mic_state_names": (
                    turn["conflicting_mic_state_names"]
                ),
                "confidently_muted_names": turn["muted_names"],
                "muted_observation_counts": (
                    turn["muted_observation_counts"]
                ),
                "observation_times": turn["observation_times"],
                "anchor": turn["anchor"],
                "anchor_turns": anchor_turns.get(turn["speaker_id"], []),
                "layout_prominence_votes": turn["layout_prominence_votes"],
                "layout_resolution": turn["layout_resolution"],
                "narrowing_steps": [
                    step for step in narrowing_steps
                    if step["speaker_id"] == turn["speaker_id"]
                ],
                "fallback_reason": turn["fallback_reason"],
            }
            for turn in turns
        ],
        "speaker_anchors": anchors,
        "speaker_conflicts": speaker_conflicts,
        "narrowing_steps": narrowing_steps,
    }
    return output, diagnostics


def resolve_truncated_name(name, known_names, min_prefix_length=5):
    """Return a longer name only for a unique, sufficiently specific prefix."""
    normalised = _normalise_name(name)
    if len(normalised) < min_prefix_length:
        return None, "insufficient_specificity"

    matches = [
        candidate for candidate in known_names
        if _normalise_name(candidate) != normalised
        and _normalise_name(candidate).startswith(normalised)
    ]
    if len(matches) == 1:
        return matches[0], "unique_prefix_match"
    if len(matches) > 1:
        return None, "ambiguous_prefix_match"
    return None, "no_prefix_match"


def reconcile_names(observations):
    """Resolve only unique OCR prefixes; preserve all other distinct strings."""
    known_names = sorted({
        participant["name"]
        for observation in observations
        for participant in observation["participants"]
        if participant.get("ocr_confidence", 0) >= 0.9
    })
    prefix_matches = defaultdict(list)
    for candidate in known_names:
        normalised_candidate = _normalise_name(candidate)
        for prefix_length in range(5, len(normalised_candidate)):
            prefix_matches[normalised_candidate[:prefix_length]].append(
                candidate
            )

    diagnostics = []
    for observation in observations:
        for participant in observation["participants"]:
            name = participant["name"]
            normalised = _normalise_name(name)
            if len(normalised) < 5:
                continue
            possible_matches = prefix_matches.get(normalised, [])
            if not possible_matches:
                continue
            resolved = (
                possible_matches[0] if len(possible_matches) == 1 else None
            )
            reason = (
                "unique_prefix_match"
                if resolved else "ambiguous_prefix_match"
            )
            diagnostics.append({
                "timestamp": observation["timestamp"],
                "ocr_name": name,
                "resolution": resolved,
                "reason": reason,
            })
            if resolved:
                participant["name"] = resolved
                layout_cue = observation.get("layout_cue", {})
                if layout_cue.get("candidate_name") == name:
                    layout_cue["candidate_name"] = resolved
    return diagnostics
