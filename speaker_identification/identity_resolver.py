from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .manual_identity_store import (
    IdentityStoreError,
    ManualIdentityStore,
)


def resolve_speaker_identity(
    recordings_dir: str | Path,
    meeting_id: str | None,
    speaker_id: str | None,
    turn_id: str | None,
) -> dict[str, Any]:
    """Resolve one turn against only the matching meeting's identity sidecar."""
    normalized_speaker_id = str(speaker_id or "").strip() or "UNKNOWN"
    normalized_turn_id = str(turn_id or "").strip()
    normalized_meeting_id = str(meeting_id or "").strip()
    base = {
        "meeting_id": normalized_meeting_id or None,
        "turn_id": normalized_turn_id or None,
        "speaker_id": normalized_speaker_id,
        "display_name": normalized_speaker_id,
        "participant_id": None,
        "participant_name": None,
        "identity_status": "UNKNOWN",
        "identity_source": None,
        "verification_status": "UNKNOWN",
        "mapping_status": "UNAVAILABLE",
    }
    if not normalized_meeting_id or not normalized_turn_id:
        return base

    try:
        store = ManualIdentityStore(Path(recordings_dir))
        resolved = store.resolve_identity(
            normalized_meeting_id,
            normalized_turn_id,
            normalized_speaker_id,
        )
        snapshot = store.get_sidecar(normalized_meeting_id)
        base.update({
            "meeting_id": normalized_meeting_id,
            "turn_id": normalized_turn_id,
            "speaker_id": normalized_speaker_id,
            "display_name": resolved["display_name"],
            "participant_id": resolved["participant_id"],
            "mapping_status": resolved["mapping_status"],
            "identity_source": resolved.get("identity_source"),
        })
        verification_status = resolved["verification_status"]
        if verification_status == "VERIFIED":
            base.update({
                "participant_name": resolved["display_name"],
                "identity_status": "VERIFIED",
                "verification_status": "VERIFIED",
                "identity_source": resolved.get("identity_source"),
            })
        elif verification_status == "UNVERIFIED":
            base.update({
                "identity_status": "UNVERIFIED",
                "verification_status": "UNVERIFIED",
                "identity_source": resolved.get("identity_source"),
                "candidate_name": resolved["candidate_name"],
            })
        elif snapshot["mapping_status"] == "STALE":
            base["mapping_status"] = "STALE"
        return base
    except IdentityStoreError:
        return base


def verified_identity_is_supported(identity: dict[str, Any]) -> bool:
    if identity.get("identity_status") != "VERIFIED":
        return False

    verification_method = identity.get("verification_method")
    if verification_method in {
        "first_party_speaker_mapping",
        "human_confirmation",
    }:
        return True
    if verification_method not in {
        "repeated_timestamped_zoho_active_speaker_indicator",
        "repeated_timestamped_zoom_gallery_active_speaker_border",
    }:
        return False
    if identity.get("active_speaker_indicator_validated") is not True:
        return False

    verified_turn_ids = identity.get("verified_turn_ids")
    if not isinstance(verified_turn_ids, list):
        return False
    return len({
        str(turn_id).strip()
        for turn_id in verified_turn_ids
        if str(turn_id).strip()
    }) >= 2


def _repeated_track_labels(
    label_observations: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    by_track: dict[str, Counter[str]] = defaultdict(Counter)
    details: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    track_counts: Counter[str] = Counter()
    for item in label_observations:
        track_id = item.get("participant_tile_id") or item.get("track_id")
        raw_label = item.get("candidate_name")
        label = " ".join(str(raw_label or "").split())
        if (
            not track_id
            or not label
            or item.get("participant_name_candidate") is False
            or item.get("association_status") != "SPATIAL_CANDIDATE"
        ):
            continue
        track_id = str(track_id)
        by_track[track_id][label] += 1
        details[(track_id, label)].append(item)
        track_counts[label] += 1

    labels = {}
    duplicate_labels = set()
    for track_id, counts in by_track.items():
        ranked = counts.most_common()
        if len(ranked) != 1:
            continue
        name, count = ranked[0]
        if track_counts[name] < 2:
            continue
        if sum(1 for other in by_track.values() if name in other) > 1:
            duplicate_labels.add(name)
            continue
        labels[track_id] = {
            "candidate_name": name,
            "observations": count,
            "evidence_ids": [
                str(item["evidence_id"])
                for item in details[(track_id, name)]
                if item.get("evidence_id")
            ],
        }
    return labels, duplicate_labels


def resolve_identities(
    recording_id: str,
    speaker_ids: list[str],
    label_observations: list[dict[str, Any]],
    speaker_track_candidates: dict[str, dict[str, Any]],
    first_party_mapping: dict[str, dict[str, Any]] | None = None,
    human_confirmations: dict[str, dict[str, Any]] | None = None,
    speaker_ui_candidates: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve names from trusted mappings, confirmations, or validated UI evidence."""
    first_party_mapping = first_party_mapping or {}
    human_confirmations = human_confirmations or {}
    speaker_ui_candidates = speaker_ui_candidates or {}
    repeated_labels, duplicate_labels = _repeated_track_labels(label_observations)
    evidence_by_track: dict[str, list[str]] = defaultdict(list)
    for item in label_observations:
        track_id = item.get("participant_tile_id") or item.get("track_id")
        if (
            track_id
            and item.get("candidate_name")
            and item.get("participant_name_candidate") is not False
            and item.get("evidence_id")
        ):
            evidence_by_track[str(track_id)].append(str(item["evidence_id"]))

    speakers = {}
    for speaker_id in speaker_ids:
        trusted = first_party_mapping.get(speaker_id)
        confirmed = human_confirmations.get(speaker_id)
        if trusted or confirmed:
            mapping = trusted or confirmed
            participant_name = str(mapping.get("participant_name") or "").strip()
            if not participant_name:
                raise ValueError(
                    f"Trusted identity for {speaker_id} has no participant_name."
                )
            evidence_source = (
                ["first_party_speaker_mapping"] if trusted else ["human_confirmation"]
            )
            speakers[speaker_id] = {
                "speaker_id": speaker_id,
                "participant_id": mapping.get("participant_id"),
                "participant_name": participant_name,
                "candidate_name": None,
                "identity_status": "VERIFIED",
                "confidence": None,
                "evidence_ids": list(mapping.get("evidence_ids", [])),
                "evidence_source": evidence_source,
                "verification_method": evidence_source[0],
            }
            continue

        ui_candidate = speaker_ui_candidates.get(speaker_id, {})
        ui_name = str(ui_candidate.get("candidate_name") or "").strip()
        ui_status = ui_candidate.get("identity_status")
        ui_verified = verified_identity_is_supported(ui_candidate)
        if ui_name and ui_status in {"VERIFIED", "UNVERIFIED"}:
            verified = ui_verified
            speakers[speaker_id] = {
                "speaker_id": speaker_id,
                "participant_id": None,
                "participant_name": ui_name if verified else None,
                "candidate_name": None if verified else ui_name,
                "identity_status": "VERIFIED" if verified else "UNVERIFIED",
                "confidence": None,
                "evidence_ids": list(ui_candidate.get("evidence_ids", [])),
                "verified_turn_ids": list(
                    ui_candidate.get("verified_turn_ids") or []
                ),
                "evidence_source": list(
                    ui_candidate.get("evidence_source", [])
                ),
                "verification_method": (
                    ui_candidate.get("verification_method")
                    if verified
                    else None
                ),
            }
            continue

        candidate = speaker_track_candidates.get(speaker_id, {})
        track_id = candidate.get("candidate_track_id")
        label = repeated_labels.get(str(track_id)) if track_id else None
        if label:
            speakers[speaker_id] = {
                "speaker_id": speaker_id,
                "participant_id": None,
                "participant_name": None,
                "candidate_name": label["candidate_name"],
                "identity_status": "UNVERIFIED",
                "confidence": None,
                "evidence_ids": list(dict.fromkeys(
                    label["evidence_ids"] + evidence_by_track.get(str(track_id), [])
                )),
                "evidence_source": [
                    "video_ocr",
                    "face_track_spatial_association",
                    "turn_mouth_motion_candidate",
                ],
                "verification_method": None,
            }
        else:
            speakers[speaker_id] = {
                "speaker_id": speaker_id,
                "participant_id": None,
                "participant_name": None,
                "candidate_name": None,
                "identity_status": "UNKNOWN",
                "confidence": None,
                "evidence_ids": [],
                "evidence_source": [],
                "verification_method": None,
            }

    return {
        "schema_version": 1,
        "recording_id": recording_id,
        "speakers": speakers,
        "unresolved_duplicate_labels": sorted(duplicate_labels),
    }
