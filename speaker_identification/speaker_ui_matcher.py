from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any


_NAME_TITLES = {"cr", "councillor", "councilor", "mayor"}


def _name_tokens(name: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", name).casefold()
    normalized = normalized.replace("’", "'").replace("`", "'")
    tokens = re.findall(r"[a-z0-9]+", normalized)
    if len(tokens) > 1 and tokens[0] in _NAME_TITLES:
        tokens = tokens[1:]
    return tokens


def _name_variant_similarity(left: str, right: str) -> float:
    left_tokens = _name_tokens(left)
    right_tokens = _name_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    joined_left = " ".join(left_tokens)
    joined_right = " ".join(right_tokens)
    ratio = SequenceMatcher(None, joined_left, joined_right).ratio()
    shorter = min(len(joined_left), len(joined_right))
    prefix_match = (
        shorter >= 5
        and (
            joined_left.startswith(joined_right[:shorter])
            or joined_right.startswith(joined_left[:shorter])
        )
    )
    token_overlap = len(set(left_tokens) & set(right_tokens))
    token_ratio = token_overlap / max(
        len(set(left_tokens)),
        len(set(right_tokens)),
    )
    return max(ratio, 0.92 if prefix_match else 0.0, token_ratio)


def _reconcile_name_variants(
    names: list[str],
    tile_ids: list[str | None],
) -> str | None:
    usable_names = [name.strip() for name in names if name.strip()]
    if not usable_names:
        return None
    unique_names = set(usable_names)
    if len(unique_names) == 1:
        return usable_names[0]
    if len(set(tile_id for tile_id in tile_ids if tile_id)) > 1:
        return None
    ranked_names = sorted(
        unique_names,
        key=lambda name: (
            len(_name_tokens(name)),
            len(" ".join(_name_tokens(name))),
            len(re.findall(r"[A-Za-z]", name)),
        ),
        reverse=True,
    )
    canonical_name = ranked_names[0]
    same_tile = (
        len(tile_ids) == len(usable_names)
        and tile_ids
        and all(tile_id for tile_id in tile_ids)
        and len(set(tile_ids)) == 1
    )
    for name in usable_names:
        similarity = _name_variant_similarity(canonical_name, name)
        canonical_tokens = _name_tokens(canonical_name)
        candidate_tokens = _name_tokens(name)
        one_name_is_partial = (
            canonical_tokens
            and candidate_tokens
            and (
                canonical_tokens[0] == candidate_tokens[0]
                or candidate_tokens[0].startswith(canonical_tokens[0])
                or canonical_tokens[0].startswith(candidate_tokens[0])
            )
            and (
                len(canonical_tokens) == len(candidate_tokens)
                or len(canonical_tokens) == 1
                or len(candidate_tokens) == 1
            )
        )
        if similarity < 0.82 and not (same_tile and one_name_is_partial):
            return None
    return canonical_name


def discover_participant_names(
    active_tile_observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_tile: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for observation in active_tile_observations:
        if (
            observation.get("active_speaker_indicator_verified") is not True
            or not observation.get("participant_name")
            or not observation.get("participant_tile_id")
        ):
            continue
        by_tile[str(observation["participant_tile_id"])].append(observation)

    candidates: dict[str, dict[str, Any]] = {}
    for tile_id, observations in by_tile.items():
        names = [
            str(item["participant_name"]).strip()
            for item in observations
            if str(item.get("participant_name") or "").strip()
        ]
        tile_ids = [tile_id] * len(names)
        canonical = _reconcile_name_variants(names, tile_ids)
        if canonical is None:
            continue
        record = candidates.setdefault(
            canonical,
            {
                "participant_name": canonical,
                "tile_ids": set(),
                "observation_count": 0,
                "timestamps": [],
            },
        )
        record["tile_ids"].add(tile_id)
        record["observation_count"] += len(observations)
        record["timestamps"].extend(
            float(item["timestamp"])
            for item in observations
            if item.get("timestamp") is not None
        )

    merged: list[dict[str, Any]] = []
    for record in candidates.values():
        name = record["participant_name"]
        existing = next(
            (
                item
                for item in merged
                if _name_variant_similarity(
                    str(item["participant_name"]),
                    name,
                ) >= 0.92
            ),
            None,
        )
        if existing is None:
            merged.append(record)
        else:
            existing["tile_ids"].update(record["tile_ids"])
            existing["observation_count"] += record["observation_count"]
            existing["timestamps"].extend(record["timestamps"])

    result = []
    for record in merged:
        timestamps = record["timestamps"]
        result.append({
            "participant_name": record["participant_name"],
            "tile_ids": sorted(record["tile_ids"]),
            "observation_count": record["observation_count"],
            "first_seen_seconds": (
                round(min(timestamps), 3) if timestamps else None
            ),
            "last_seen_seconds": (
                round(max(timestamps), 3) if timestamps else None
            ),
        })
    return sorted(
        result,
        key=lambda item: (
            -int(item["observation_count"]),
            str(item["participant_name"]),
        ),
    )


def match_turns_to_ui_speakers(
    turns: list[dict[str, Any]],
    active_tile_observations: list[dict[str, Any]],
    audio_video_offset_seconds: float | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    matches = []
    for turn in turns:
        turn_id = str(turn.get("turn_id") or "")
        speaker_id = str(turn.get("speaker_id") or "UNKNOWN")
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        if turn.get("overlap"):
            matches.append({
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "status": "AMBIGUOUS",
                "participant_name": None,
                "candidate_name": None,
                "evidence_ids": [],
                "reason": "Pyannote marked this turn as overlapping.",
            })
            continue
        if audio_video_offset_seconds is None:
            matches.append({
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "status": "UNAVAILABLE",
                "participant_name": None,
                "candidate_name": None,
                "evidence_ids": [],
                "reason": "Audio/video offset is unknown.",
            })
            continue

        video_start = start - audio_video_offset_seconds
        video_end = end - audio_video_offset_seconds
        interval_observations = [
            item
            for item in active_tile_observations
            if video_start <= float(item.get("timestamp", -1.0)) <= video_end
        ]
        if any(
            item.get("active_speaker_indicator_ambiguous") is True
            for item in interval_observations
        ):
            matches.append({
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "status": "AMBIGUOUS",
                "participant_name": None,
                "candidate_name": None,
                "evidence_ids": list(dict.fromkeys(
                    str(evidence_id)
                    for item in interval_observations
                    for evidence_id in item.get("evidence_ids", [])
                )),
                "reason": (
                    "Multiple Zoho active-speaker indicators were present "
                    "during this turn."
                ),
            })
            continue

        speaking_samples = [
            item
            for item in interval_observations
            if item.get("status") == "CANDIDATE"
            and item.get("participant_name")
            and item.get("active_speaker_indicator_verified") is True
        ]
        samples = speaking_samples
        counts = Counter(
            str(item["participant_name"])
            for item in samples
        )
        tile_ids = [
            str(item.get("participant_tile_id") or "")
            or None
            for item in samples
        ]
        reconciled_name = _reconcile_name_variants(
            [str(item["participant_name"]) for item in samples],
            tile_ids,
        )
        if reconciled_name is not None:
            counts = Counter({reconciled_name: len(samples)})
        evidence_ids = list(dict.fromkeys(
            str(evidence_id)
            for item in samples
            for evidence_id in item.get("evidence_ids", [])
        ))
        if not counts:
            matches.append({
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "status": "UNKNOWN",
                "participant_name": None,
                "candidate_name": None,
                "evidence_ids": [],
                "reason": "No active participant tile overlapped this turn.",
            })
            continue

        if len(counts) != 1:
            matches.append({
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "status": "AMBIGUOUS",
                "participant_name": None,
                "candidate_name": None,
                "evidence_ids": evidence_ids,
                "candidate_counts": dict(counts),
                "reason": "Different participant tiles were active during this turn.",
            })
            continue

        candidate_name, support = counts.most_common(1)[0]
        zoom_border_active = any(
            "zoom_gallery_active_speaker_border"
            in item.get("evidence_source", [])
            for item in samples
        )
        display_name_source = (
            "zoom_gallery_display_name"
            if zoom_border_active
            else "zoho_video_display_name"
        )
        active_indicator_source = (
            "zoom_gallery_active_speaker_border"
            if zoom_border_active
            else "zoho_active_speaker_indicator"
        )
        verified = (
            bool(speaking_samples)
            and all(
                item.get("active_speaker_indicator_verified") is True
                for item in samples
            )
        )
        status = "VERIFIED" if verified else "UNVERIFIED"
        matches.append({
            "turn_id": turn_id,
            "speaker_id": speaker_id,
            "status": status,
            "participant_name": candidate_name if status == "VERIFIED" else None,
            "candidate_name": candidate_name,
            "supporting_observations": support,
            "active_observations": len(samples),
            "active_speaker_indicator_verified": verified,
            "unique_unmuted_mic_candidate": False,
            "evidence_ids": evidence_ids,
            "participant_tile_id": (
                tile_ids[0]
                if tile_ids and all(tile_id == tile_ids[0] for tile_id in tile_ids)
                else None
            ),
            "evidence_source": [
                "pyannote_turn_timing",
                display_name_source,
                active_indicator_source,
            ],
            "reason": (
                "A meeting active-speaker indicator matched "
                "this diarized speech turn."
            ),
        })

    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for match in matches:
        if match.get("candidate_name"):
            by_speaker[str(match["speaker_id"])].append(match)

    speaker_candidates = {}
    for speaker_id, speaker_matches in by_speaker.items():
        name_counts = Counter(
            str(item["candidate_name"])
            for item in speaker_matches
        )
        reconciled_name = _reconcile_name_variants(
            [
                str(item["candidate_name"])
                for item in speaker_matches
            ],
            [
                str(item.get("participant_tile_id") or "") or None
                for item in speaker_matches
            ],
        )
        if len(name_counts) != 1 and reconciled_name is None:
            speaker_candidates[speaker_id] = {
                "candidate_name": None,
                "identity_status": "UNKNOWN",
                "conflicting_candidate_names": sorted(name_counts),
                "supporting_turn_count": sum(name_counts.values()),
                "evidence_ids": list(dict.fromkeys(
                    evidence_id
                    for item in speaker_matches
                    for evidence_id in item.get("evidence_ids", [])
                )),
                "reason": (
                    "This diarization speaker ID overlapped multiple named "
                    "active participant tiles."
                ),
            }
            continue

        candidate_name = reconciled_name or name_counts.most_common(1)[0][0]
        turn_count = len(speaker_matches)
        verified_turn_ids = sorted({
            str(item.get("turn_id") or "")
            for item in speaker_matches
            if item["status"] == "VERIFIED"
            and item.get("active_speaker_indicator_verified") is True
            and str(item.get("turn_id") or "")
        })
        verified_turn_count = len(verified_turn_ids)
        verified_indicator_observations = sum(
            int(item.get("active_observations", 0))
            for item in speaker_matches
            if item["status"] == "VERIFIED"
        )
        every_observed_turn_agrees = reconciled_name is not None
        repeated_indicator_evidence = verified_turn_count >= 2
        verified = (
            turn_count >= 2
            and repeated_indicator_evidence
            and every_observed_turn_agrees
            and all(
                item["status"] != "VERIFIED"
                or item.get("active_speaker_indicator_verified") is True
                for item in speaker_matches
            )
        )
        zoom_border_active = any(
            "zoom_gallery_active_speaker_border"
            in item.get("evidence_source", [])
            for item in speaker_matches
        )
        display_name_source = (
            "zoom_gallery_display_name"
            if zoom_border_active
            else "zoho_video_display_name"
        )
        active_indicator_source = (
            "zoom_gallery_active_speaker_border"
            if zoom_border_active
            else "zoho_active_speaker_indicator"
        )
        candidate_evidence_source = [
            display_name_source,
            "pyannote_turn_timing",
        ]
        if verified_indicator_observations:
            candidate_evidence_source.append(active_indicator_source)
        speaker_candidates[speaker_id] = {
            "candidate_name": candidate_name,
            "identity_status": "VERIFIED" if verified else "UNVERIFIED",
            "active_speaker_indicator_validated": (
                verified and repeated_indicator_evidence
            ),
            "supporting_turn_count": turn_count,
            "verified_turn_count": verified_turn_count,
            "verified_turn_ids": verified_turn_ids,
            "active_speaker_indicator_observations": (
                verified_indicator_observations
            ),
            "active_speaker_indicator_verified": (
                verified and repeated_indicator_evidence
            ),
            "evidence_ids": list(dict.fromkeys(
                evidence_id
                for item in speaker_matches
                for evidence_id in item.get("evidence_ids", [])
            )),
            "evidence_source": candidate_evidence_source,
            "verification_method": (
                (
                    "repeated_timestamped_zoom_gallery_active_speaker_border"
                    if zoom_border_active
                    else "repeated_timestamped_zoho_active_speaker_indicator"
                )
                if verified and repeated_indicator_evidence
                else None
            ),
            "reason": (
                "Repeated, non-conflicting meeting active-speaker indicators "
                "matched this diarization speaker."
                if verified
                else (
                    "A visible active-speaker indicator and OCR label were "
                    "observed, but the speaker ID lacks consistent evidence "
                    "across two distinct, non-overlapping speaking turns."
                )
            ),
        }

    for match in matches:
        candidate = speaker_candidates.get(str(match["speaker_id"]), {})
        reconciled_match_name = (
            candidate.get("candidate_name")
            if (
                candidate.get("candidate_name")
                and match.get("candidate_name")
                and _name_variant_similarity(
                    str(candidate["candidate_name"]),
                    str(match["candidate_name"]),
                ) >= 0.82
            )
            else None
        )
        if (
            candidate.get("identity_status") == "VERIFIED"
            and (
                candidate.get("candidate_name") == match.get("candidate_name")
                or reconciled_match_name == candidate.get("candidate_name")
            )
        ):
            match["status"] = "VERIFIED"
            match["participant_name"] = candidate["candidate_name"]
            match["active_speaker_indicator_validated"] = (
                candidate.get("active_speaker_indicator_validated") is True
            )

    return matches, speaker_candidates
