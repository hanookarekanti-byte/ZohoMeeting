from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_identity_confirmations(
    path: Path,
    recording_id: str,
    turns: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return {}

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not read identity confirmations from {path}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Identity confirmations must be a JSON object.")
    if data.get("schema_version") != 1:
        raise ValueError("Identity confirmations require schema_version 1.")
    if data.get("recording_id") != recording_id:
        raise ValueError(
            "Identity confirmation recording_id does not match the recording."
        )
    confirmations = data.get("confirmations")
    if not isinstance(confirmations, list):
        raise ValueError("Identity confirmations must contain a list.")

    turns_by_id = {}
    for turn in turns:
        turn_id = str(turn.get("turn_id") or "").strip()
        if not turn_id:
            continue
        if turn_id in turns_by_id:
            raise ValueError(
                f"Canonical transcript contains duplicate turn_id {turn_id}."
            )
        turns_by_id[turn_id] = turn

    resolved: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(confirmations):
        if not isinstance(item, dict):
            raise ValueError(
                f"Identity confirmation {index} must be a JSON object."
            )

        speaker_id = str(item.get("speaker_id") or "").strip()
        if not speaker_id or speaker_id in {"UNKNOWN", "SPEAKER_UNKNOWN"}:
            raise ValueError(
                f"Identity confirmation {index} requires a stable speaker_id."
            )
        if speaker_id in resolved:
            raise ValueError(
                f"Duplicate identity confirmation for {speaker_id}."
            )

        participant_name = " ".join(
            str(item.get("participant_name") or "").split()
        )
        if not participant_name:
            raise ValueError(
                f"Identity confirmation for {speaker_id} requires participant_name."
            )

        evidence_turn_ids = item.get("evidence_turn_ids")
        if not isinstance(evidence_turn_ids, list) or not evidence_turn_ids:
            raise ValueError(
                f"Identity confirmation for {speaker_id} requires "
                "at least one evidence_turn_id."
            )
        evidence_ids = []
        seen_evidence_ids = set()
        for value in evidence_turn_ids:
            turn_id = str(value).strip()
            if not turn_id or turn_id in seen_evidence_ids:
                raise ValueError(
                    f"Invalid or duplicate evidence_turn_id for {speaker_id}."
                )
            turn = turns_by_id.get(turn_id)
            if turn is None:
                raise ValueError(
                    f"Evidence turn {turn_id} was not found in the transcript."
                )
            if str(turn.get("speaker_id") or "").strip() != speaker_id:
                raise ValueError(
                    f"Evidence turn {turn_id} does not belong to {speaker_id}."
                )
            if turn.get("overlap"):
                raise ValueError(
                    f"Evidence turn {turn_id} is marked as overlapping."
                )
            seen_evidence_ids.add(turn_id)
            evidence_ids.append(turn_id)

        participant_id = item.get("participant_id")
        normalized_participant_id = (
            str(participant_id).strip()
            if participant_id is not None
            else ""
        )
        resolved[speaker_id] = {
            "participant_id": normalized_participant_id or None,
            "participant_name": participant_name,
            "evidence_ids": evidence_ids,
        }

    return resolved
