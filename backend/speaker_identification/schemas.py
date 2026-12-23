from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

IdentityStatus = Literal["VERIFIED", "UNVERIFIED", "UNKNOWN"]
SPEAKER_TURN_MERGE_GAP_SECONDS = 1.2


def transcript_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def transcript_turns(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    turns = transcript.get("conversation") or transcript.get("segments") or []
    if not isinstance(turns, list):
        raise ValueError("Transcript conversation must be a list.")
    if any(not isinstance(turn, dict) for turn in turns):
        raise ValueError("Transcript turns must be JSON objects.")
    return turns


def transcript_speaker_ids(
    transcript: dict[str, Any],
    turns: list[dict[str, Any]] | None = None,
) -> list[str]:
    values = transcript.get("speaker_ids") or []
    if not isinstance(values, list):
        raise ValueError("Transcript speaker_ids must be a list.")

    ordered = []
    seen = set()
    for value in values:
        speaker_id = str(value).strip()
        if speaker_id and speaker_id not in seen:
            ordered.append(speaker_id)
            seen.add(speaker_id)

    for turn in turns if turns is not None else transcript_turns(transcript):
        speaker_id = str(turn.get("speaker_id") or "").strip()
        if speaker_id and speaker_id not in seen:
            ordered.append(speaker_id)
            seen.add(speaker_id)
    return ordered


def empty_speaker_map(
    recording_id: str,
    speaker_ids: list[str],
    source_transcript_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "recording_id": recording_id,
        "source_transcript_sha256": source_transcript_sha256,
        "speakers": {
            speaker_id: {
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
            for speaker_id in speaker_ids
        },
    }


def identified_transcript(
    transcript: dict[str, Any],
    speaker_map: dict[str, Any],
    turn_identities: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result = deepcopy(transcript)
    turns = transcript_turns(result)
    speaker_entries = speaker_map.get("speakers", {})
    turn_identities = turn_identities or {}

    for turn in turns:
        turn_id = str(turn.get("turn_id") or "")
        speaker_id = str(turn.get("speaker_id") or "").strip()
        global_entry = speaker_entries.get(speaker_id, {})
        turn_entry = turn_identities.get(turn_id)
        turn_status = turn_entry.get("status") if turn_entry else None
        globally_confirmed = (
            global_entry.get("identity_status") == "VERIFIED"
            and global_entry.get("verification_method")
            in {
                "first_party_speaker_mapping",
                "human_confirmation",
                "repeated_timestamped_zoho_active_speaker_indicator",
                "repeated_timestamped_zoom_gallery_active_speaker_border",
            }
        )
        evidence_scope = "none"
        if globally_confirmed:
            entry = global_entry
            evidence_scope = "speaker"
        elif turn_status == "VERIFIED":
            entry = {
                **global_entry,
                **turn_entry,
                "identity_status": "VERIFIED",
            }
            evidence_scope = "turn"
        elif turn_status == "UNVERIFIED":
            entry = {
                **global_entry,
                **turn_entry,
                "identity_status": "UNVERIFIED",
            }
            evidence_scope = "turn"
        elif turn_status in {"AMBIGUOUS", "UNAVAILABLE"}:
            entry = {
                **global_entry,
                "participant_name": None,
                "candidate_name": None,
                "identity_status": "UNKNOWN",
                "evidence_ids": list(turn_entry.get("evidence_ids", [])),
                "evidence_source": list(
                    turn_entry.get("evidence_source", [])
                ),
                "verification_method": None,
            }
            evidence_scope = "turn"
        elif global_entry.get("identity_status") == "VERIFIED":
            entry = global_entry
            evidence_scope = "speaker"
        else:
            entry = {
                **global_entry,
                "participant_name": None,
                "candidate_name": None,
                "identity_status": "UNKNOWN",
                "evidence_ids": [],
                "evidence_source": [],
                "verification_method": None,
            }
        status = entry.get("identity_status", "UNKNOWN")
        verified = status == "VERIFIED"
        participant_name = entry.get("participant_name") if verified else None
        candidate_name = (
            entry.get("candidate_name")
            if status == "UNVERIFIED"
            else None
        )
        turn["speaker_name"] = participant_name
        turn["identity_status"] = status
        turn["speaker_identity"] = {
            "participant_id": entry.get("participant_id") if verified else None,
            "participant_name": participant_name,
            "candidate_name": candidate_name,
            "identity_status": status,
            "confidence": entry.get("confidence") if verified else None,
            "evidence_ids": (
                list(entry.get("evidence_ids", []))
                if evidence_scope == "turn"
                else []
            ),
            "turn_evidence_ids": (
                list(entry.get("evidence_ids", []))
                if evidence_scope == "turn"
                else []
            ),
            "speaker_evidence_ids": (
                list(global_entry.get("evidence_ids", []))
                if evidence_scope == "speaker"
                else []
            ),
            "evidence_scope": evidence_scope,
            "evidence_source": list(entry.get("evidence_source", [])),
            "verification_method": (
                entry.get("verification_method") if verified else None
            ),
        }

    result["speakers"] = [
        {
            "speaker_id": speaker_id,
            "participant_id": entry.get("participant_id"),
            "participant_name": entry.get("participant_name"),
            "candidate_name": entry.get("candidate_name"),
            "identity_status": entry.get("identity_status", "UNKNOWN"),
            "confidence": entry.get("confidence"),
            "evidence_ids": list(entry.get("evidence_ids", [])),
            "evidence_source": list(entry.get("evidence_source", [])),
            "verification_method": entry.get("verification_method"),
        }
        for speaker_id, entry in speaker_entries.items()
    ]
    return result


def speaker_turn_transcript(
    transcript: dict[str, Any],
    source_transcript_sha256: str,
    merge_gap_seconds: float = SPEAKER_TURN_MERGE_GAP_SECONDS,
) -> dict[str, Any]:
    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be non-negative.")

    ordered_turns = []
    for index, source_turn in enumerate(transcript_turns(transcript), start=1):
        turn = deepcopy(source_turn)
        try:
            turn["start"] = float(turn["start"])
            turn["end"] = float(turn["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Turn {turn.get('turn_id', index)} must have numeric start and end."
            ) from exc
        if turn["end"] < turn["start"]:
            raise ValueError(
                f"Turn {turn.get('turn_id', index)} ends before it starts."
            )
        turn["speaker_id"] = str(
            turn.get("speaker_id") or "SPEAKER_UNKNOWN"
        ).strip()
        turn["text"] = str(turn.get("text") or "").strip()
        turn["_source_turn_ids"] = list(
            turn.get("source_turn_ids")
            or [str(turn.get("turn_id") or f"TURN_{index:04d}")]
        )
        ordered_turns.append(turn)

    ordered_turns.sort(key=lambda turn: (turn["start"], turn["end"]))
    grouped_turns: list[dict[str, Any]] = []
    for turn in ordered_turns:
        previous = grouped_turns[-1] if grouped_turns else None
        gap = turn["start"] - previous["end"] if previous else None
        can_merge = (
            previous is not None
            and previous["speaker_id"] == turn["speaker_id"]
            and previous["speaker_name"]
            == (
                turn.get("speaker_name")
                if turn.get("identity_status") == "VERIFIED"
                else None
            )
            and previous["identity_status"]
            == turn.get("identity_status", "UNKNOWN")
            and 0 <= gap <= merge_gap_seconds
            and not previous["overlap"]
            and not turn.get("overlap", False)
        )
        if can_merge:
            previous["end"] = max(previous["end"], turn["end"])
            previous["text"] = " ".join(
                value for value in (previous["text"], turn["text"]) if value
            )
            previous["_source_turn_ids"].extend(turn["_source_turn_ids"])
            previous["_source_chunks"].extend(turn.get("source_chunks", []))
            previous["_words"].extend(deepcopy(turn.get("words", [])))
            continue

        grouped_turns.append({
            "turn_id": (
                str(turn["turn_id"])
                if turn.get("turn_id")
                else None
            ),
            "speaker_id": turn["speaker_id"],
            "speaker_name": (
                turn.get("speaker_name")
                if turn.get("identity_status") == "VERIFIED"
                else None
            ),
            "identity_status": turn.get("identity_status", "UNKNOWN"),
            "start": turn["start"],
            "end": turn["end"],
            "text": turn["text"],
            "overlap": bool(turn.get("overlap", False)),
            "_source_turn_ids": turn["_source_turn_ids"],
            "_source_chunks": list(turn.get("source_chunks", [])),
            "_words": deepcopy(turn.get("words", [])),
            "_word_timestamps_available": turn.get(
                "word_timestamps_available"
            ),
        })

    conversation = []
    for index, turn in enumerate(grouped_turns, start=1):
        item = {
            "turn_id": turn["turn_id"] or f"TURN_{index:04d}",
            "source_turn_ids": list(dict.fromkeys(turn["_source_turn_ids"])),
            "speaker_id": turn["speaker_id"],
            "speaker_name": turn["speaker_name"],
            "identity_status": turn["identity_status"],
            "start": round(turn["start"], 3),
            "end": round(turn["end"], 3),
            "text": turn["text"],
            "overlap": turn["overlap"],
            "source_chunks": list(dict.fromkeys(turn["_source_chunks"])),
        }
        if turn["_words"]:
            item["words"] = turn["_words"]
        elif turn["_word_timestamps_available"] is not None:
            item["word_timestamps_available"] = (
                turn["_word_timestamps_available"]
            )
        conversation.append(item)

    speakers = []
    speaker_entries = transcript.get("speakers") or []
    if isinstance(speaker_entries, dict):
        speaker_entries = list(speaker_entries.values())
    entries_by_id = {
        str(entry.get("speaker_id") or ""): entry
        for entry in speaker_entries
        if isinstance(entry, dict)
    }
    for speaker_id in dict.fromkeys(
        turn["speaker_id"] for turn in conversation
    ):
        entry = entries_by_id.get(speaker_id, {})
        verified = (
            entry.get("identity_status") == "VERIFIED"
            and bool(entry.get("participant_name"))
        )
        speakers.append({
            "speaker_id": speaker_id,
            "speaker_name": (
                str(entry["participant_name"]).strip() if verified else None
            ),
            "identity_status": (
                "VERIFIED" if verified else entry.get("identity_status", "UNKNOWN")
            ),
        })

    return {
        "schema_version": 1,
        "recording_id": transcript.get("recording_id"),
        "source_transcript_sha256": source_transcript_sha256,
        "turn_merge_gap_seconds": merge_gap_seconds,
        "source_turn_count": len(ordered_turns),
        "turn_count": len(conversation),
        "speakers": speakers,
        "conversation": conversation,
    }
