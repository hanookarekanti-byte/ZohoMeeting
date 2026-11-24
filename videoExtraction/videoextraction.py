from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings\webcamevideoFolder\webcameonVideo.mp4"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output"
REUSABLE_AUDIO_JSON = (
    PROJECT_ROOT
    / "experiments"
    / "speaker_identity_comparison"
    / "webcam_on_vs_audio_only"
    / "audio_only_diarization.json"
)
REUSABLE_VIDEO_MANIFEST = (
    PROJECT_ROOT
    / "experiments"
    / "speaker_identity_comparison"
    / "webcam_on_vs_audio_only"
    / "stage1_preparation.json"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _find_executable(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found).resolve()

    try:
        from project_config import get_ffmpeg_bin

        binary_dir = get_ffmpeg_bin()
    except (ImportError, OSError):
        binary_dir = None

    if binary_dir:
        suffix = ".exe" if os.name == "nt" else ""
        candidate = Path(binary_dir) / f"{name}{suffix}"
        if candidate.is_file():
            return candidate.resolve()
    return None


def _load_matching_cached_turns(
    video_path: Path,
    video_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if not REUSABLE_AUDIO_JSON.is_file() or not REUSABLE_VIDEO_MANIFEST.is_file():
        return None

    manifest = _load_json(REUSABLE_VIDEO_MANIFEST)
    source = manifest.get("source") or {}
    audio = _load_json(REUSABLE_AUDIO_JSON)

    manifest_video = str(source.get("path") or "")
    audio_video = str(audio.get("source_video") or "")
    if (
        os.path.normcase(os.path.abspath(manifest_video))
        != os.path.normcase(str(video_path))
        or os.path.normcase(os.path.abspath(audio_video))
        != os.path.normcase(str(video_path))
        or str(source.get("sha256") or "").lower() != video_sha256.lower()
    ):
        return None

    turns = audio.get("turns")
    if not isinstance(turns, list) or not turns:
        return None
    return turns, {
        "source": str(REUSABLE_AUDIO_JSON),
        "method": "reused_hash-matched_audio_diarization",
        "model": audio.get("model"),
        "device": audio.get("device"),
        "compute_type": audio.get("compute_type"),
    }


def _extract_audio(ffmpeg: Path, video_path: Path, output_dir: Path) -> Path:
    audio_path = output_dir / "audio_16khz_mono.wav"
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]
    subprocess.run(command, check=True)
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg did not produce a usable audio file.")
    return audio_path


def _run_existing_transcription(
    video_path: Path,
    output_dir: Path,
    ffmpeg: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    audio_path = _extract_audio(ffmpeg, video_path, output_dir)
    whisperx_output = output_dir / "whisperx_pipeline"
    environment = os.environ.copy()
    environment["WHISPERX_OUTPUT_DIR"] = str(whisperx_output)

    ffmpeg_dir = str(ffmpeg.parent)
    environment["PATH"] = (
        ffmpeg_dir + os.pathsep + environment.get("PATH", "")
    )
    command = [
        sys.executable,
        str(PROJECT_ROOT / "whisperx_full_diarization" / "run_pipeline.py"),
        "--audio",
        str(audio_path),
        "--model",
        "base",
        "--language",
        "en",
        "--chunk-seconds",
        "300",
        "--overlap-seconds",
        "2",
    ]
    print("[AUDIO] No matching cached transcript; running the project WhisperX/Pyannote pipeline.")
    subprocess.run(command, check=True, env=environment, cwd=PROJECT_ROOT)

    transcript_path = whisperx_output / "final_transcript.json"
    transcript = _load_json(transcript_path)
    turns = transcript.get("conversation")
    if not isinstance(turns, list) or not turns:
        raise RuntimeError(
            f"The transcription pipeline produced no conversation turns: {transcript_path}"
        )
    return turns, {
        "source": str(transcript_path),
        "method": "project_whisperx_pipeline",
        "model": transcript.get("processing", {}).get("model", "base"),
        "device": transcript.get("processing", {}).get("device"),
        "compute_type": transcript.get("processing", {}).get("compute_types"),
    }


def _normalize_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    seen_ids = set()
    for index, turn in enumerate(turns, start=1):
        if not isinstance(turn, dict):
            continue
        try:
            start = float(turn["start"])
            end = float(turn["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Transcript turn {index} has invalid timestamps.") from error
        if start < 0 or end < start:
            raise ValueError(f"Transcript turn {index} has an invalid time interval.")

        speaker_id = str(turn.get("speaker_id") or "SPEAKER_UNKNOWN").strip()
        turn_id = str(turn.get("turn_id") or f"TURN_{index:05d}").strip()
        if turn_id in seen_ids:
            raise ValueError(f"Transcript contains duplicate turn ID {turn_id}.")
        seen_ids.add(turn_id)
        normalized.append({
            "turn_id": turn_id,
            "speaker_id": speaker_id or "SPEAKER_UNKNOWN",
            "start": start,
            "end": end,
            "text": str(turn.get("text") or "").strip(),
            "overlap": bool(turn.get("overlap", False)),
            "words": turn.get("words") if isinstance(turn.get("words"), list) else [],
        })
    normalized.sort(key=lambda item: (item["start"], item["end"], item["turn_id"]))
    if not normalized:
        raise ValueError("No valid transcript turns were found.")
    return normalized


def _mark_cross_speaker_overlaps(turns: list[dict[str, Any]]) -> None:
    for left_index, left in enumerate(turns):
        for right_index in range(left_index + 1, len(turns)):
            right = turns[right_index]
            if right["start"] >= left["end"]:
                break
            if left["speaker_id"] != right["speaker_id"]:
                left["overlap"] = True
                right["overlap"] = True


def _speaker_resolution(
    speaker_map: dict[str, Any],
    speaker_id: str,
) -> dict[str, Any]:
    entry = (speaker_map.get("speakers") or {}).get(speaker_id, {})
    status = str(entry.get("identity_status") or "UNKNOWN").upper()
    name = str(entry.get("participant_name") or "").strip()
    candidate = str(entry.get("candidate_name") or "").strip() or None

    if status == "VERIFIED" and name:
        participant = name
    else:
        participant = "UNKNOWN"
        if status not in {"UNVERIFIED", "UNKNOWN"}:
            status = "UNKNOWN"
    return {
        "participant": participant,
        "identity_status": status,
        "candidate_name": candidate if participant == "UNKNOWN" else None,
        "verification_method": entry.get("verification_method"),
        "evidence_ids": entry.get("evidence_ids") or [],
    }


def _build_timeline(
    turns: list[dict[str, Any]],
    speaker_map: dict[str, Any],
    merge_gap_seconds: float,
) -> list[dict[str, Any]]:
    _mark_cross_speaker_overlaps(turns)
    merged: list[dict[str, Any]] = []

    for turn in turns:
        identity = _speaker_resolution(speaker_map, turn["speaker_id"])
        segment = {
            "start": round(turn["start"], 3),
            "end": round(turn["end"], 3),
            "participant": identity["participant"],
            "speaker_id": turn["speaker_id"],
            "identity_status": identity["identity_status"],
            "candidate_name": identity["candidate_name"],
            "overlap": turn["overlap"],
            "text": turn["text"],
            "source_turn_ids": [turn["turn_id"]],
        }

        previous = merged[-1] if merged else None
        gap = (
            segment["start"] - previous["end"]
            if previous is not None
            else None
        )
        can_merge = (
            previous is not None
            and previous["speaker_id"] == segment["speaker_id"]
            and previous["participant"] == segment["participant"]
            and previous["identity_status"] == segment["identity_status"]
            and previous["candidate_name"] == segment["candidate_name"]
            and isinstance(gap, (int, float))
            and 0 <= gap <= merge_gap_seconds
            and not previous["overlap"]
            and not segment["overlap"]
        )
        if can_merge:
            previous["end"] = max(previous["end"], segment["end"])
            if segment["text"]:
                previous["text"] = " ".join(
                    part for part in (previous["text"], segment["text"]) if part
                )
            previous["source_turn_ids"].extend(segment["source_turn_ids"])
        else:
            merged.append(segment)
    return merged


def _face_track_summary(identity_evidence: dict[str, Any]) -> list[dict[str, Any]]:
    tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for observation in identity_evidence.get("video_observations") or []:
        if not isinstance(observation, dict):
            continue
        track_id = str(
            observation.get("participant_tile_id")
            or observation.get("track_id")
            or ""
        ).strip()
        if not track_id:
            continue
        tracks[track_id].append({
            "timestamp": observation.get("timestamp"),
            "bbox": observation.get("bbox"),
            "detection_score": observation.get("face_detection_score"),
            "evidence_id": observation.get("evidence_id"),
            "raw_track_id": observation.get("track_id"),
        })
    return [
        {
            "visual_track_id": track_id,
            "observation_count": len(observations),
            "first_seen_seconds": min(
                float(item["timestamp"])
                for item in observations
                if item.get("timestamp") is not None
            ),
            "last_seen_seconds": max(
                float(item["timestamp"])
                for item in observations
                if item.get("timestamp") is not None
            ),
            "observations": observations,
            "identity_status": "VISUAL_TRACK_ONLY",
        }
        for track_id, observations in sorted(tracks.items())
        if any(item.get("timestamp") is not None for item in observations)
    ]


def _configure_tesseract(custom_path: str | None) -> str | None:
    if custom_path:
        candidate = Path(custom_path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Tesseract executable not found: {candidate}")
        os.environ["ZOHOMEETINGIQ_TESSERACT_CMD"] = str(candidate)
        return str(candidate)
    configured = os.environ.get("ZOHOMEETINGIQ_TESSERACT_CMD")
    if configured:
        return configured
    found = shutil.which("tesseract")
    if found:
        return str(Path(found).resolve())
    windows_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    return str(windows_default) if windows_default.is_file() else None


def run(
    video_path: Path,
    output_dir: Path,
    sampling_interval_seconds: float,
    merge_gap_seconds: float,
    maximum_turns: int,
    force_transcription: bool,
    tesseract_path: str | None,
    inspect_only: bool,
) -> dict[str, Any] | None:
    video_path = video_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if sampling_interval_seconds <= 0:
        raise ValueError("Sampling interval must be greater than zero.")
    if merge_gap_seconds < 0:
        raise ValueError("Merge gap cannot be negative.")

    output_dir.mkdir(parents=True, exist_ok=True)
    video_sha256 = _sha256_file(video_path)
    print(f"[VIDEO] {video_path}")
    print(f"[VIDEO] SHA-256: {video_sha256}")

    if inspect_only:
        cached = _load_matching_cached_turns(video_path, video_sha256)
        print(
            "[AUDIO] Matching diarization available."
            if cached
            else "[AUDIO] No matching diarization cache; runtime transcription will be needed."
        )
        print(f"[OUTPUT] {output_dir}")
        return None

    ffmpeg = _find_executable("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError(
            "FFmpeg was not found. Install FFmpeg or add ffmpeg.exe to PATH."
        )
    ffmpeg_dir = str(ffmpeg.parent)
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(ffmpeg_dir)

    tesseract_executable = _configure_tesseract(tesseract_path)
    cached = None if force_transcription else _load_matching_cached_turns(
        video_path,
        video_sha256,
    )
    if cached:
        raw_turns, audio_metadata = cached
        print(f"[AUDIO] Reusing hash-matched diarization: {audio_metadata['source']}")
    else:
        raw_turns, audio_metadata = _run_existing_transcription(
            video_path,
            output_dir,
            ffmpeg,
        )

    turns = _normalize_turns(raw_turns)
    input_transcript = output_dir / "identity_input_transcript.json"
    _write_json(input_transcript, {
        "recording_id": video_path.stem,
        "duration_seconds": max(turn["end"] for turn in turns),
        "speaker_ids": sorted({turn["speaker_id"] for turn in turns}),
        "conversation": turns,
        "source_video": str(video_path),
        "source_video_sha256": video_sha256,
    })

    print("[IDENTITY] Detecting visual faces and reading meeting UI with project Tesseract.")
    from speaker_identification.pipeline import run_identity_pipeline

    identity_dir = output_dir / "identity_evidence"
    identity_result = run_identity_pipeline(
        recording_id=video_path.stem,
        video_path=video_path,
        transcript_path=input_transcript,
        output_dir=identity_dir,
        first_party_mapping={},
        human_confirmations={},
        maximum_turns=maximum_turns or len(turns),
        frames_per_second=1.0 / sampling_interval_seconds,
        sampling_interval_seconds=sampling_interval_seconds,
        transition_window_seconds=0.75,
    )

    speaker_map = _load_json(Path(identity_result["speaker_map_path"]))
    identity_evidence = _load_json(Path(identity_result["identity_evidence_path"]))
    timeline = _build_timeline(turns, speaker_map, merge_gap_seconds)
    visual_track_candidates = identity_evidence.get("speaker_track_candidates") or {}
    speakers = []
    for speaker_id in sorted({turn["speaker_id"] for turn in turns}):
        resolution = _speaker_resolution(speaker_map, speaker_id)
        visual_candidate = visual_track_candidates.get(speaker_id, {})
        candidate_track_id = visual_candidate.get("candidate_track_id")
        visual_track_candidate = (
            {
                "visual_track_id": str(candidate_track_id),
                "status": visual_candidate.get("verification_status", "UNVERIFIED"),
                "supporting_turn_count": visual_candidate.get("supporting_turn_count"),
                "competing_track_count": visual_candidate.get("competing_track_count"),
            }
            if candidate_track_id
            else None
        )
        speakers.append({
            "speaker_id": speaker_id,
            **resolution,
            "visual_track_candidate": visual_track_candidate,
        })
        if candidate_track_id:
            for segment in timeline:
                if segment["speaker_id"] == speaker_id:
                    segment["visual_track_candidate_id"] = str(candidate_track_id)
                    segment["visual_track_candidate_status"] = (
                        visual_candidate.get("verification_status", "UNVERIFIED")
                    )

    result = {
        "schema_version": 1,
        "source_video": str(video_path),
        "source_video_sha256": video_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "audio_transcription": audio_metadata,
        "visual_models": {
            "ocr": "Tesseract 5, English (eng), project ParticipantOCR preprocessing",
            "face_detection": identity_evidence.get("models", {}).get("face_detector"),
            "face_recognition": "NOT USED",
            "face_to_speaker_rule": (
                "A name is used only when the existing meeting-UI active-speaker "
                "evidence and diarized turn timing meet the project verification rules."
            ),
            "sampling_interval_seconds": sampling_interval_seconds,
            "merge_gap_seconds": merge_gap_seconds,
        },
        "speaker_count": len(speakers),
        "input_turn_count": len(turns),
        "merged_segment_count": len(timeline),
        "speakers": speakers,
        "segments": timeline,
        "visual_face_tracks": _face_track_summary(identity_evidence),
        "evidence_files": {
            "speaker_map": str(identity_result["speaker_map_path"]),
            "identity_evidence": str(identity_result["identity_evidence_path"]),
            "identified_transcript": str(identity_result["identified_transcript_path"]),
            "identity_input_transcript": str(input_transcript),
        },
        "identity_status_counts": identity_result["identity_status_counts"],
        "limitations": [
            "Face tracks are temporary visual tracks, not real-world face identities.",
            "The script does not use facial recognition, face embeddings, or voiceprints.",
            "Audio-to-face links are mouth-motion candidates only and are not identity proof.",
            "OCR names without a verified timestamped active-speaker match remain candidates; "
            "the participant field stays UNKNOWN.",
            "Automated UI verification is conservative and has not been calibrated against "
            "a manually labeled accuracy set.",
            "Overlapping diarized speech is kept as separate overlapping segments.",
        ],
    }

    json_path = output_dir / "speaker_timeline.json"
    text_path = output_dir / "speaker_timeline.txt"
    _write_json(json_path, result)

    with text_path.open("w", encoding="utf-8") as handle:
        handle.write("Speaker timeline (verified names only)\n")
        handle.write(f"Source: {video_path}\n\n")
        for segment in timeline:
            name = segment["participant"]
            if segment.get("candidate_name"):
                name += f" (candidate: {segment['candidate_name']})"
            handle.write(
                f"{segment['start']:.3f} - {segment['end']:.3f} | "
                f"{name} | {segment['speaker_id']} | "
                f"{segment['identity_status']} | "
                f"overlap={str(segment['overlap']).lower()}\n"
            )

    reread = _load_json(json_path)
    if (
        len(reread.get("segments", [])) != len(timeline)
        or reread.get("source_video_sha256") != video_sha256
    ):
        raise RuntimeError("Output JSON validation failed.")

    print(f"[DONE] Speakers: {len(speakers)}")
    print(f"[DONE] Diarized turns: {len(turns)}")
    print(f"[DONE] Merged segments: {len(timeline)}")
    print(f"[DONE] Identity status: {identity_result['identity_status_counts']}")
    print(f"[OUTPUT] {json_path}")
    print(f"[OUTPUT] {text_path}")
    print(f"[OUTPUT] Identity evidence: {identity_dir}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create a timestamped speaker timeline from a meeting video using "
            "project WhisperX/Pyannote, Tesseract, and visual face localization."
        )
    )
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Target video sampling interval in seconds (default: 1).",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.2,
        help="Merge same-speaker turns separated by at most this many seconds.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=0,
        help="Maximum turns to inspect visually; 0 means all turns.",
    )
    parser.add_argument(
        "--force-transcription",
        action="store_true",
        help="Rerun WhisperX/Pyannote instead of reusing a matching transcript.",
    )
    parser.add_argument(
        "--tesseract",
        help="Optional path to tesseract.exe.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Check the video and cached transcript without processing frames.",
    )
    args = parser.parse_args()

    if args.max_turns < 0:
        parser.error("--max-turns must be zero or a positive integer.")

    try:
        run(
            video_path=args.video,
            output_dir=args.output_dir,
            sampling_interval_seconds=args.interval,
            merge_gap_seconds=args.merge_gap,
            maximum_turns=args.max_turns,
            force_transcription=args.force_transcription,
            tesseract_path=args.tesseract,
            inspect_only=args.inspect_only,
        )
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
