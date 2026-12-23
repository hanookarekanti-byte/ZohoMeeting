from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Generator, Literal

from .schemas import transcript_turns


IdentityStatus = Literal["VERIFIED", "UNVERIFIED", "UNKNOWN"]
SIDECAR_NAME = "manual_speaker_map.json"
_MEETING_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_TEXT_LENGTH = 200
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


class IdentityStoreError(Exception):
    """Base class for expected identity-store errors."""


class MeetingNotFoundError(IdentityStoreError):
    pass


class InvalidTranscriptError(IdentityStoreError):
    pass


class IdentityValidationError(IdentityStoreError):
    pass


class SidecarCorruptError(IdentityStoreError):
    pass


class StaleSidecarError(IdentityStoreError):
    pass


class MappingVersionConflictError(IdentityStoreError):
    pass


class MappingNotFoundError(IdentityStoreError):
    pass


class IdentityStorageError(IdentityStoreError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_transcript_sha256(transcript_path: Path) -> str:
    digest = sha256()
    try:
        with Path(transcript_path).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise IdentityStorageError(
            "Could not read the canonical diarized transcript."
        ) from exc
    return digest.hexdigest()


def _is_timezone_aware_iso_timestamp(value: str) -> bool:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _normalize_text(value: Any, label: str, *, required: bool = False) -> str | None:
    if value is None:
        if required:
            raise IdentityValidationError(f"{label} is required.")
        return None
    if not isinstance(value, str):
        raise IdentityValidationError(f"{label} must be a string.")
    normalized = " ".join(value.split())
    if not normalized:
        if required:
            raise IdentityValidationError(f"{label} is required.")
        return None
    if len(normalized) > _MAX_TEXT_LENGTH:
        raise IdentityValidationError(
            f"{label} must be at most {_MAX_TEXT_LENGTH} characters."
        )
    return normalized


def _thread_lock(lock_key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(lock_key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[lock_key] = lock
        return lock


class ManualIdentityStore:
    """Stores reviewed speaker mappings apart from canonical transcripts."""

    def __init__(self, recordings_dir: Path):
        self.recordings_dir = Path(recordings_dir).expanduser().resolve()

    def _recording_paths(self, meeting_id: str) -> tuple[Path, Path, Path]:
        if (
            not isinstance(meeting_id, str)
            or not _MEETING_ID_PATTERN.fullmatch(meeting_id)
        ):
            raise MeetingNotFoundError("Meeting was not found.")

        recording_dir = self.recordings_dir / meeting_id
        try:
            resolved_recording_dir = recording_dir.resolve(strict=True)
            resolved_root = self.recordings_dir.resolve(strict=True)
        except OSError as exc:
            raise MeetingNotFoundError("Meeting was not found.") from exc

        if (
            not resolved_recording_dir.is_dir()
            or resolved_recording_dir.parent != resolved_root
        ):
            raise MeetingNotFoundError("Meeting was not found.")

        transcript_path = (
            resolved_recording_dir / "transcripts" / "diarized_transcript.json"
        )
        try:
            resolved_transcript = transcript_path.resolve(strict=True)
        except OSError as exc:
            raise MeetingNotFoundError(
                "Meeting has no canonical diarized transcript."
            ) from exc
        if (
            not resolved_transcript.is_file()
            or not resolved_transcript.is_relative_to(resolved_recording_dir)
        ):
            raise MeetingNotFoundError(
                "Meeting has no canonical diarized transcript."
            )

        sidecar_dir = resolved_recording_dir / "speaker_identification"
        if sidecar_dir.exists():
            try:
                if sidecar_dir.resolve(strict=True).parent != resolved_recording_dir:
                    raise MeetingNotFoundError("Meeting was not found.")
            except OSError as exc:
                raise IdentityStorageError(
                    "Could not access the identity sidecar directory."
                ) from exc
        sidecar_path = sidecar_dir / SIDECAR_NAME
        if sidecar_path.exists():
            try:
                if sidecar_path.resolve(strict=True).parent != sidecar_dir.resolve():
                    raise MeetingNotFoundError("Meeting was not found.")
            except OSError as exc:
                raise IdentityStorageError(
                    "Could not access the identity sidecar."
                ) from exc
        return resolved_recording_dir, resolved_transcript, sidecar_path

    def _transcript_context(
        self, meeting_id: str
    ) -> tuple[Path, Path, dict[str, dict[str, Any]], str]:
        recording_dir, transcript_path, sidecar_path = self._recording_paths(
            meeting_id
        )
        try:
            raw = transcript_path.read_bytes()
        except OSError as exc:
            raise IdentityStorageError(
                "Could not read the canonical diarized transcript."
            ) from exc
        digest = sha256(raw).hexdigest()
        try:
            transcript = json.loads(raw)
            if not isinstance(transcript, dict):
                raise ValueError("Transcript root must be a JSON object.")
            turns = transcript_turns(transcript)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise InvalidTranscriptError(
                "Canonical diarized transcript is malformed."
            ) from exc

        turns_by_id: dict[str, dict[str, Any]] = {}
        for index, turn in enumerate(turns, start=1):
            turn_id = str(turn.get("turn_id") or "").strip()
            speaker_id = str(turn.get("speaker_id") or "").strip()
            if not turn_id or not speaker_id:
                raise InvalidTranscriptError(
                    f"Canonical transcript turn {index} lacks a turn_id or speaker_id."
                )
            if turn_id in turns_by_id:
                raise InvalidTranscriptError(
                    f"Canonical transcript contains duplicate turn_id {turn_id}."
                )
            turns_by_id[turn_id] = turn
        return recording_dir, sidecar_path, turns_by_id, digest

    @staticmethod
    def _empty_sidecar(meeting_id: str, digest: str) -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema_version": 1,
            "meeting_id": meeting_id,
            "transcript_sha256": digest,
            "mapping_version": 0,
            "created_at": now,
            "updated_at": now,
            "speaker_mappings": {},
            "turn_overrides": {},
            "correction_history": [],
        }

    @staticmethod
    def _validate_status(entry: dict[str, Any], scope: str) -> None:
        status = entry.get("status")
        if not isinstance(status, str) or status not in {
            "VERIFIED",
            "UNVERIFIED",
            "UNKNOWN",
        }:
            raise SidecarCorruptError(
                f"{scope} mapping has an invalid status."
            )

    def _validate_entry(
        self,
        entry: Any,
        *,
        scope: Literal["speaker", "turn"],
        key: str,
        turns_by_id: dict[str, dict[str, Any]],
        validate_references: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(entry, dict):
            raise SidecarCorruptError(f"{scope.title()} mapping must be an object.")
        self._validate_status(entry, scope)

        try:
            participant_name = _normalize_text(
                entry.get("participant_name"), "participant_name"
            )
            participant_id = _normalize_text(
                entry.get("participant_id"), "participant_id"
            )
            reviewer = _normalize_text(entry.get("reviewer"), "reviewer")
            reason = _normalize_text(entry.get("reason"), "reason")
            method = _normalize_text(
                entry.get("verification_method"), "verification_method"
            )
        except IdentityValidationError as exc:
            raise SidecarCorruptError(
                f"{scope.title()} mapping contains invalid text."
            ) from exc

        status = entry["status"]
        if status != "UNKNOWN" and method not in {
            None,
            "manual_audio_review",
        }:
            raise SidecarCorruptError(
                f"{scope.title()} mapping must use manual_audio_review."
            )
        if status == "UNKNOWN":
            if participant_name is not None or participant_id is not None:
                raise SidecarCorruptError(
                    f"UNKNOWN {scope} mappings cannot contain a participant."
                )
        elif participant_name is None and participant_id is None:
            raise SidecarCorruptError(
                f"{status} {scope} mappings require a participant name or ID."
            )

        evidence = entry.get("evidence_turn_ids", [])
        if not isinstance(evidence, list):
            raise SidecarCorruptError(
                f"{scope.title()} mapping evidence_turn_ids must be a list."
            )
        evidence_ids: list[str] = []
        seen: set[str] = set()
        expected_speaker = (
            key if scope == "speaker" else
            str(turns_by_id.get(key, {}).get("speaker_id") or "").strip()
        )
        if scope == "turn" and not expected_speaker and validate_references:
            raise SidecarCorruptError(
                f"Turn override references unknown turn {key}."
            )
        for value in evidence:
            evidence_id = str(value).strip() if isinstance(value, str) else ""
            evidence_turn = turns_by_id.get(evidence_id)
            if (
                not evidence_id
                or evidence_id in seen
                or (
                    validate_references
                    and (
                        evidence_turn is None
                        or str(evidence_turn.get("speaker_id") or "").strip()
                        != expected_speaker
                    )
                )
            ):
                raise SidecarCorruptError(
                    f"{scope.title()} mapping has invalid evidence turn IDs."
                )
            seen.add(evidence_id)
            evidence_ids.append(evidence_id)
        if status != "UNKNOWN" and not evidence_ids:
            raise SidecarCorruptError(
                f"{status} {scope} mappings require evidence turn IDs."
            )
        if scope == "turn" and validate_references and key not in seen:
            raise SidecarCorruptError(
                "Turn overrides must cite the overridden turn as evidence."
            )
        if scope == "turn" and reason is None:
            raise SidecarCorruptError("Turn overrides require a reason.")

        verified_at = entry.get("verified_at")
        if verified_at is not None and (
            not isinstance(verified_at, str)
            or not _is_timezone_aware_iso_timestamp(verified_at)
        ):
            raise SidecarCorruptError(
                f"{scope.title()} mapping verified_at must be an ISO timestamp or null."
            )
        if status == "VERIFIED" and not verified_at:
            verified_at = _utc_now()
        if status != "VERIFIED":
            verified_at = None

        return {
            "participant_id": participant_id,
            "participant_name": participant_name,
            "status": status,
            "verification_method": (
                (method or "manual_audio_review")
                if status != "UNKNOWN"
                else None
            ),
            "verified_at": verified_at,
            "reviewer": reviewer,
            "evidence_turn_ids": evidence_ids,
            **({"reason": reason} if scope == "turn" or reason else {}),
        }

    def _validate_sidecar(
        self,
        sidecar: Any,
        *,
        meeting_id: str,
        digest: str,
        turns_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if not isinstance(sidecar, dict):
            raise SidecarCorruptError("Identity sidecar must be a JSON object.")
        if (
            isinstance(sidecar.get("schema_version"), bool)
            or not isinstance(sidecar.get("schema_version"), int)
            or sidecar.get("schema_version") != 1
        ):
            raise SidecarCorruptError(
                "Identity sidecar has an unsupported schema version."
            )
        if sidecar.get("meeting_id") != meeting_id:
            raise SidecarCorruptError(
                "Identity sidecar belongs to a different meeting."
            )
        sidecar_digest = sidecar.get("transcript_sha256")
        if (
            not isinstance(sidecar_digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", sidecar_digest)
        ):
            raise SidecarCorruptError(
                "Identity sidecar has an invalid transcript hash."
            )
        version = sidecar.get("mapping_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise SidecarCorruptError(
                "Identity sidecar has an invalid mapping version."
            )
        for field in ("created_at", "updated_at"):
            if (
                not isinstance(sidecar.get(field), str)
                or not _is_timezone_aware_iso_timestamp(sidecar[field])
            ):
                raise SidecarCorruptError(
                    f"Identity sidecar has an invalid {field} value."
                )

        speakers = sidecar.get("speaker_mappings")
        overrides = sidecar.get("turn_overrides")
        history = sidecar.get("correction_history")
        if not isinstance(speakers, dict) or not isinstance(overrides, dict):
            raise SidecarCorruptError(
                "Identity sidecar mappings must be JSON objects."
            )
        if not isinstance(history, list) or any(
            not isinstance(item, dict) for item in history
        ):
            raise SidecarCorruptError(
                "Identity sidecar correction_history must be a list of objects."
            )
        for item in history:
            if (
                isinstance(item.get("mapping_version"), bool)
                or not isinstance(item.get("mapping_version"), int)
                or item["mapping_version"] < 1
                or not isinstance(item.get("scope"), str)
                or item["scope"] not in {"speaker", "turn", "meeting"}
                or not isinstance(item.get("action"), str)
                or item["action"] not in {"set", "remove", "revalidate"}
                or not isinstance(item.get("mapping_id"), str)
                or not item["mapping_id"]
                or not isinstance(item.get("changed_at"), str)
                or not _is_timezone_aware_iso_timestamp(item["changed_at"])
                or not isinstance(item.get("reason"), (str, type(None)))
                or not isinstance(item.get("previous"), (dict, type(None)))
                or not isinstance(item.get("current"), (dict, type(None)))
            ):
                raise SidecarCorruptError(
                    "Identity sidecar correction_history contains an invalid entry."
                )

        validate_references = sidecar_digest == digest
        transcript_speaker_ids = {
            str(turn.get("speaker_id") or "").strip()
            for turn in turns_by_id.values()
        }
        valid_speakers: dict[str, Any] = {}
        for speaker_id, entry in speakers.items():
            if (
                not isinstance(speaker_id, str)
                or (
                    validate_references
                    and speaker_id not in transcript_speaker_ids
                )
            ):
                raise SidecarCorruptError(
                    "Identity sidecar references an unknown speaker ID."
                )
            if speaker_id == "SPEAKER_UNKNOWN":
                raise SidecarCorruptError(
                    "SPEAKER_UNKNOWN cannot have a speaker-level mapping."
                )
            valid_speakers[speaker_id] = self._validate_entry(
                entry,
                scope="speaker",
                key=speaker_id,
                turns_by_id=turns_by_id,
                validate_references=validate_references,
            )

        valid_overrides: dict[str, Any] = {}
        for turn_id, entry in overrides.items():
            if (
                not isinstance(turn_id, str)
                or (validate_references and turn_id not in turns_by_id)
            ):
                raise SidecarCorruptError(
                    "Identity sidecar references an unknown turn ID."
                )
            valid_overrides[turn_id] = self._validate_entry(
                entry,
                scope="turn",
                key=turn_id,
                turns_by_id=turns_by_id,
                validate_references=validate_references,
            )

        return {
            "schema_version": 1,
            "meeting_id": meeting_id,
            "transcript_sha256": sidecar_digest,
            "mapping_version": version,
            "created_at": sidecar["created_at"],
            "updated_at": sidecar["updated_at"],
            "speaker_mappings": valid_speakers,
            "turn_overrides": valid_overrides,
            "correction_history": deepcopy(history),
        }

    def _read_sidecar(
        self,
        sidecar_path: Path,
        *,
        meeting_id: str,
        digest: str,
        turns_by_id: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        if not sidecar_path.exists():
            return self._empty_sidecar(meeting_id, digest), False
        try:
            raw_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SidecarCorruptError(
                "Identity sidecar is unreadable or malformed."
            ) from exc
        sidecar = self._validate_sidecar(
            raw_sidecar,
            meeting_id=meeting_id,
            digest=digest,
            turns_by_id=turns_by_id,
        )
        return sidecar, True

    @staticmethod
    def _snapshot(
        sidecar: dict[str, Any],
        *,
        digest: str,
        exists: bool,
    ) -> dict[str, Any]:
        result = deepcopy(sidecar)
        is_stale = sidecar["transcript_sha256"] != digest
        result.update(
            {
                "mapping_status": "STALE" if is_stale else "CURRENT",
                "current_transcript_sha256": digest,
                "sidecar_exists": exists,
                "mappings_applicable": not is_stale,
            }
        )
        return result

    def get_sidecar(self, meeting_id: str) -> dict[str, Any]:
        _, sidecar_path, turns_by_id, digest = self._transcript_context(meeting_id)
        sidecar, exists = self._read_sidecar(
            sidecar_path,
            meeting_id=meeting_id,
            digest=digest,
            turns_by_id=turns_by_id,
        )
        return self._snapshot(sidecar, digest=digest, exists=exists)

    def get_status(self, meeting_id: str) -> dict[str, Any]:
        snapshot = self.get_sidecar(meeting_id)
        return {
            "meeting_id": meeting_id,
            "mapping_status": snapshot["mapping_status"],
            "sidecar_exists": snapshot["sidecar_exists"],
            "mapping_version": snapshot["mapping_version"],
            "transcript_sha256": snapshot["transcript_sha256"],
            "current_transcript_sha256": snapshot["current_transcript_sha256"],
            "mappings_applicable": snapshot["mappings_applicable"],
        }

    def get_transcript_turns(self, meeting_id: str) -> dict[str, Any]:
        _, _, turns_by_id, digest = self._transcript_context(meeting_id)
        turns = []
        for turn_id, turn in turns_by_id.items():
            try:
                start = float(turn["start"])
                end = float(turn["end"])
            except (KeyError, TypeError, ValueError) as exc:
                raise InvalidTranscriptError(
                    f"Transcript turn {turn_id} has invalid timestamps."
                ) from exc
            if start < 0 or end < start:
                raise InvalidTranscriptError(
                    f"Transcript turn {turn_id} has an invalid time interval."
                )
            turns.append(
                {
                    "turn_id": turn_id,
                    "start": start,
                    "end": end,
                    "speaker_id": str(turn["speaker_id"]).strip(),
                    "text": str(turn.get("text") or ""),
                    "overlap": bool(turn.get("overlap", False)),
                }
            )
        turns.sort(key=lambda turn: (turn["start"], turn["end"], turn["turn_id"]))
        return {
            "meeting_id": meeting_id,
            "transcript_sha256": digest,
            "turns": turns,
        }

    @contextmanager
    def _exclusive_lock(self, lock_path: Path) -> Generator[None, None, None]:
        key = str(lock_path.resolve())
        with _thread_lock(key):
            try:
                if lock_path.exists() and (
                    lock_path.resolve(strict=True).parent
                    != lock_path.parent.resolve()
                ):
                    raise IdentityStorageError(
                        "Could not lock the identity sidecar."
                    )
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                handle = lock_path.open("a+b")
            except (OSError, IdentityStorageError) as exc:
                raise IdentityStorageError(
                    "Could not lock the identity sidecar."
                ) from exc
            with handle:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0, os.SEEK_END)
                        if handle.tell() == 0:
                            handle.write(b"\0")
                            handle.flush()
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                except OSError as exc:
                    raise IdentityStorageError(
                        "Could not lock the identity sidecar."
                    ) from exc
                try:
                    yield
                finally:
                    try:
                        if os.name == "nt":
                            handle.seek(0)
                            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    except OSError as exc:
                        raise IdentityStorageError(
                            "Could not unlock the identity sidecar."
                        ) from exc

    @staticmethod
    def _atomic_write(sidecar_path: Path, sidecar: dict[str, Any]) -> None:
        temporary_path: Path | None = None
        try:
            sidecar_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".manual_speaker_map_",
                suffix=".tmp",
                dir=sidecar_path.parent,
            )
            temporary_path = Path(temporary_name)
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(sidecar, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, sidecar_path)
        except (OSError, TypeError, ValueError) as exc:
            raise IdentityStorageError(
                "Could not safely save the identity sidecar."
            ) from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError as exc:
                    raise IdentityStorageError(
                        "Could not clean up a temporary identity sidecar."
                    ) from exc

    def _save_locked(
        self,
        *,
        meeting_id: str,
        sidecar_path: Path,
        turns_by_id: dict[str, dict[str, Any]],
        digest: str,
        sidecar: dict[str, Any],
        allow_stale: bool = False,
    ) -> dict[str, Any]:
        _, _, _, latest_digest = self._transcript_context(meeting_id)
        if latest_digest != digest:
            raise StaleSidecarError(
                "Transcript changed during the identity update; reload and review."
            )
        validated = self._validate_sidecar(
            sidecar,
            meeting_id=meeting_id,
            digest=digest,
            turns_by_id=turns_by_id,
        )
        if not allow_stale and validated["transcript_sha256"] != digest:
            raise StaleSidecarError(
                "Transcript hash changed; review and revalidate the mapping first."
            )
        self._atomic_write(sidecar_path, validated)
        return self._snapshot(validated, digest=digest, exists=True)

    def create_empty_sidecar(self, meeting_id: str) -> dict[str, Any]:
        _, sidecar_path, turns_by_id, digest = self._transcript_context(meeting_id)
        with self._exclusive_lock(sidecar_path.with_suffix(".lock")):
            current, exists = self._read_sidecar(
                sidecar_path,
                meeting_id=meeting_id,
                digest=digest,
                turns_by_id=turns_by_id,
            )
            if exists:
                snapshot = self._snapshot(current, digest=digest, exists=True)
                if snapshot["mapping_status"] == "STALE":
                    raise StaleSidecarError(
                        "Transcript hash changed; review and revalidate the mapping first."
                    )
                return snapshot
            return self._save_locked(
                meeting_id=meeting_id,
                sidecar_path=sidecar_path,
                turns_by_id=turns_by_id,
                digest=digest,
                sidecar=current,
            )

    def save_sidecar(
        self,
        meeting_id: str,
        sidecar: dict[str, Any],
        *,
        expected_mapping_version: int,
    ) -> dict[str, Any]:
        _, sidecar_path, turns_by_id, digest = self._transcript_context(meeting_id)
        with self._exclusive_lock(sidecar_path.with_suffix(".lock")):
            current, exists = self._read_sidecar(
                sidecar_path,
                meeting_id=meeting_id,
                digest=digest,
                turns_by_id=turns_by_id,
            )
            current_version = current["mapping_version"]
            if (
                isinstance(expected_mapping_version, bool)
                or not isinstance(expected_mapping_version, int)
                or expected_mapping_version < 0
                or expected_mapping_version != current_version
            ):
                raise MappingVersionConflictError(
                    "Mapping version changed; reload before saving."
                )
            if exists and current["transcript_sha256"] != digest:
                raise StaleSidecarError(
                    "Transcript hash changed; review and revalidate the mapping first."
                )
            candidate = self._validate_sidecar(
                deepcopy(sidecar),
                meeting_id=meeting_id,
                digest=digest,
                turns_by_id=turns_by_id,
            )
            if candidate["transcript_sha256"] != digest:
                raise StaleSidecarError(
                    "Transcript hash changed; review and revalidate the mapping first."
                )
            if candidate["correction_history"] != current["correction_history"]:
                raise IdentityValidationError(
                    "Correction history is managed by the identity store."
                )

            next_version = current_version + 1
            for scope, field in (
                ("speaker", "speaker_mappings"),
                ("turn", "turn_overrides"),
            ):
                current_mappings = current[field]
                candidate_mappings = candidate[field]
                if not current_mappings.keys() <= candidate_mappings.keys():
                    raise IdentityValidationError(
                        "Mappings must be removed through the explicit delete operation."
                    )
                for mapping_key, mapping in candidate_mappings.items():
                    previous = current_mappings.get(mapping_key)
                    if previous == mapping:
                        continue
                    candidate["correction_history"].append(
                        {
                            "mapping_version": next_version,
                            "scope": scope,
                            "mapping_id": mapping_key,
                            "action": "set",
                            "changed_at": _utc_now(),
                            "reason": (
                                mapping.get("reason")
                                or "Updated through validated sidecar save."
                            ),
                            "previous": deepcopy(previous),
                            "current": deepcopy(mapping),
                        }
                    )
            candidate["created_at"] = current["created_at"]
            candidate["mapping_version"] = next_version
            candidate["updated_at"] = _utc_now()
            return self._save_locked(
                meeting_id=meeting_id,
                sidecar_path=sidecar_path,
                turns_by_id=turns_by_id,
                digest=digest,
                sidecar=candidate,
            )

    def _mutate(
        self,
        meeting_id: str,
        *,
        expected_mapping_version: int,
        operation: str,
        mapping_scope: str,
        mapping_key: str | None,
        value: Any = None,
        reason: str | None = None,
        confirm: bool = False,
    ) -> dict[str, Any]:
        _, sidecar_path, turns_by_id, digest = self._transcript_context(meeting_id)
        with self._exclusive_lock(sidecar_path.with_suffix(".lock")):
            sidecar, exists = self._read_sidecar(
                sidecar_path,
                meeting_id=meeting_id,
                digest=digest,
                turns_by_id=turns_by_id,
            )
            is_stale = exists and sidecar["transcript_sha256"] != digest
            if is_stale and operation not in {"set", "remove", "revalidate"}:
                raise StaleSidecarError(
                    "Transcript hash changed; review and revalidate the mapping first."
                )
            if (
                isinstance(expected_mapping_version, bool)
                or not isinstance(expected_mapping_version, int)
                or expected_mapping_version < 0
                or expected_mapping_version != sidecar["mapping_version"]
            ):
                raise MappingVersionConflictError(
                    "Mapping version changed; reload before saving."
                )

            if operation == "revalidate":
                if not is_stale:
                    raise IdentityValidationError(
                        "Identity sidecar is not stale."
                    )
                if not confirm:
                    raise IdentityValidationError(
                        "Explicit confirmation is required to revalidate mappings."
                    )
                previous_hash = sidecar["transcript_sha256"]
                self._validate_sidecar(
                    sidecar,
                    meeting_id=meeting_id,
                    digest=digest,
                    turns_by_id=turns_by_id,
                )
                sidecar["transcript_sha256"] = digest
                sidecar = self._validate_sidecar(
                    sidecar,
                    meeting_id=meeting_id,
                    digest=digest,
                    turns_by_id=turns_by_id,
                )
                mapping_scope = "meeting"
                mapping_key = meeting_id
                previous = {"transcript_sha256": previous_hash}
                current = {"transcript_sha256": digest}
                action = "revalidate"
            else:
                if mapping_scope not in {"speaker", "turn"}:
                    raise IdentityValidationError("Unsupported mapping scope.")
                if not isinstance(mapping_key, str) or not mapping_key:
                    raise IdentityValidationError("Mapping ID is required.")

                if mapping_scope == "speaker":
                    mapping_table = sidecar["speaker_mappings"]
                    if not (
                        is_stale
                        and operation == "remove"
                        and mapping_key in mapping_table
                    ) and mapping_key not in {
                        str(turn.get("speaker_id") or "").strip()
                        for turn in turns_by_id.values()
                    }:
                        raise IdentityValidationError("Speaker ID was not found.")
                    if mapping_key == "SPEAKER_UNKNOWN":
                        raise IdentityValidationError(
                            "SPEAKER_UNKNOWN cannot have a speaker-level mapping."
                        )
                    entry_scope: Literal["speaker", "turn"] = "speaker"
                else:
                    mapping_table = sidecar["turn_overrides"]
                    if not (
                        is_stale
                        and operation == "remove"
                        and mapping_key in mapping_table
                    ) and mapping_key not in turns_by_id:
                        raise IdentityValidationError("Turn ID was not found.")
                    entry_scope = "turn"

                previous = deepcopy(mapping_table.get(mapping_key))
                if operation == "set":
                    try:
                        mapping_table[mapping_key] = self._validate_entry(
                            value,
                            scope=entry_scope,
                            key=mapping_key,
                            turns_by_id=turns_by_id,
                        )
                    except SidecarCorruptError as exc:
                        raise IdentityValidationError(str(exc)) from exc
                    action = "set"
                elif operation == "remove":
                    if not confirm:
                        raise IdentityValidationError(
                            "Explicit confirmation is required to remove a mapping."
                        )
                    if mapping_key not in mapping_table:
                        raise MappingNotFoundError("Identity mapping was not found.")
                    del mapping_table[mapping_key]
                    action = "remove"
                else:
                    raise IdentityValidationError("Unsupported mapping operation.")

            normalized_reason = _normalize_text(reason, "reason")
            if operation in {"remove", "revalidate"} and normalized_reason is None:
                raise IdentityValidationError(
                    "A reason is required for this operation."
                )
            sidecar["correction_history"].append(
                {
                    "mapping_version": sidecar["mapping_version"] + 1,
                    "scope": mapping_scope,
                    "mapping_id": mapping_key,
                    "action": action,
                    "changed_at": _utc_now(),
                    "reason": normalized_reason,
                    "previous": previous,
                    "current": (
                        current
                        if operation == "revalidate"
                        else deepcopy(mapping_table.get(mapping_key))
                    ),
                }
            )
            sidecar["mapping_version"] += 1
            sidecar["updated_at"] = _utc_now()
            return self._save_locked(
                meeting_id=meeting_id,
                sidecar_path=sidecar_path,
                turns_by_id=turns_by_id,
                digest=digest,
                sidecar=sidecar,
                allow_stale=is_stale,
            )

    def set_speaker_mapping(
        self,
        meeting_id: str,
        speaker_id: str,
        mapping: dict[str, Any],
        *,
        expected_mapping_version: int,
    ) -> dict[str, Any]:
        return self._mutate(
            meeting_id,
            expected_mapping_version=expected_mapping_version,
            operation="set",
            mapping_scope="speaker",
            mapping_key=speaker_id,
            value=mapping,
        )

    def set_turn_override(
        self,
        meeting_id: str,
        turn_id: str,
        mapping: dict[str, Any],
        *,
        expected_mapping_version: int,
    ) -> dict[str, Any]:
        return self._mutate(
            meeting_id,
            expected_mapping_version=expected_mapping_version,
            operation="set",
            mapping_scope="turn",
            mapping_key=turn_id,
            value=mapping,
        )

    def remove_speaker_mapping(
        self,
        meeting_id: str,
        speaker_id: str,
        *,
        expected_mapping_version: int,
        confirm: bool,
        reason: str,
    ) -> dict[str, Any]:
        return self._mutate(
            meeting_id,
            expected_mapping_version=expected_mapping_version,
            operation="remove",
            mapping_scope="speaker",
            mapping_key=speaker_id,
            confirm=confirm,
            reason=reason,
        )

    def remove_turn_override(
        self,
        meeting_id: str,
        turn_id: str,
        *,
        expected_mapping_version: int,
        confirm: bool,
        reason: str,
    ) -> dict[str, Any]:
        return self._mutate(
            meeting_id,
            expected_mapping_version=expected_mapping_version,
            operation="remove",
            mapping_scope="turn",
            mapping_key=turn_id,
            confirm=confirm,
            reason=reason,
        )

    def revalidate_sidecar(
        self,
        meeting_id: str,
        *,
        expected_mapping_version: int,
        confirm_mappings_reviewed: bool,
        reason: str,
    ) -> dict[str, Any]:
        return self._mutate(
            meeting_id,
            expected_mapping_version=expected_mapping_version,
            operation="revalidate",
            mapping_scope="meeting",
            mapping_key=meeting_id,
            confirm=confirm_mappings_reviewed,
            reason=reason,
        )

    def resolve_identity(
        self,
        meeting_id: str,
        turn_id: str,
        speaker_id: str,
    ) -> dict[str, Any]:
        _, _, turns_by_id, digest = self._transcript_context(meeting_id)
        turn = turns_by_id.get(turn_id)
        if turn is None:
            raise IdentityValidationError("Turn ID was not found.")
        if str(turn.get("speaker_id") or "").strip() != speaker_id:
            raise IdentityValidationError(
                "Speaker ID does not match the specified turn."
            )
        snapshot = self.get_sidecar(meeting_id)
        base = {
            "display_name": speaker_id,
            "speaker_id": speaker_id,
            "verification_status": "UNKNOWN",
            "identity_verified": False,
            "candidate_name": None,
            "participant_id": None,
            "mapping_status": snapshot["mapping_status"],
            "transcript_sha256": digest,
            "identity_source": None,
        }
        if snapshot["mapping_status"] == "STALE":
            return base

        speaker_mapping = snapshot["speaker_mappings"].get(speaker_id)
        turn_mapping = snapshot["turn_overrides"].get(turn_id)
        selected: dict[str, Any] | None = None
        if turn_mapping and turn_mapping["status"] == "VERIFIED":
            selected = turn_mapping
        elif turn_mapping and turn_mapping["status"] == "UNKNOWN":
            return base
        elif speaker_mapping and speaker_mapping["status"] == "VERIFIED":
            selected = speaker_mapping
        elif turn_mapping and turn_mapping["status"] == "UNVERIFIED":
            selected = turn_mapping
        elif speaker_mapping and speaker_mapping["status"] == "UNVERIFIED":
            selected = speaker_mapping
        if selected is None or selected["status"] == "UNKNOWN":
            return base

        if selected["status"] == "VERIFIED":
            base.update(
                {
                    "display_name": selected["participant_name"] or speaker_id,
                    "verification_status": "VERIFIED",
                    "identity_verified": True,
                    "participant_id": selected["participant_id"],
                    "identity_source": (
                        "turn_override"
                        if selected is turn_mapping
                        else "speaker_mapping"
                    ),
                }
            )
        else:
            base.update(
                {
                    "verification_status": "UNVERIFIED",
                    "candidate_name": selected["participant_name"],
                    "participant_id": selected["participant_id"],
                    "identity_source": (
                        "turn_override"
                        if selected is turn_mapping
                        else "speaker_mapping"
                    ),
                }
            )
        return base
