from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from diarization.run_60s_analysis import extract_audio, make_diarization
from diarization.time_format import format_timestamp


EXPERIMENT_ROOT = Path(__file__).resolve().parent


def video_duration_seconds(video_path: Path, ffprobe: str) -> float:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(result.stdout.strip())
    if duration <= 0:
        raise RuntimeError(f"Invalid source video duration: {duration}")
    return duration


def _resolve_run_directory(
    video_path: Path,
    duration_seconds: float,
    output_dir: Path | None,
) -> Path:
    if output_dir is None:
        duration_label = f"{duration_seconds:g}".replace(".", "p")
        recording_key = hashlib.sha256(
            str(Path(video_path).resolve()).casefold().encode("utf-8")
        ).hexdigest()[:12]
        run_dir = (
            EXPERIMENT_ROOT
            / "diarization"
            / f"run_0_{duration_label}s_{recording_key}"
        )
    else:
        requested = Path(output_dir)
        run_dir = (
            requested.resolve()
            if requested.is_absolute()
            else (EXPERIMENT_ROOT / requested).resolve()
        )
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty; choose a new directory: {run_dir}"
            )
    try:
        run_dir.relative_to(EXPERIMENT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(
            "Output directory must be inside the Zoho_ASD_Test project."
        ) from exc
    return run_dir


def add_formatted_timestamps(
    diarization: dict[str, Any],
    duration_seconds: float,
) -> bool:
    changed = False

    def set_timestamp(record: dict[str, Any], key: str, seconds: float) -> None:
        nonlocal changed
        formatted = format_timestamp(seconds)
        if record.get(key) != formatted:
            record[key] = formatted
            changed = True

    source_interval = diarization.get("source_interval")
    if not isinstance(source_interval, dict):
        raise ValueError("Diarization JSON has no valid source_interval object.")
    set_timestamp(source_interval, "start_timestamp", 0.0)
    set_timestamp(source_interval, "end_timestamp", duration_seconds)
    set_timestamp(diarization, "duration_timestamp", duration_seconds)

    turns = diarization.get("turns")
    if not isinstance(turns, list):
        raise ValueError("Diarization JSON has no valid turns list.")
    for turn in turns:
        set_timestamp(turn, "start_timestamp", float(turn["start"]))
        set_timestamp(turn, "end_timestamp", float(turn["end"]))
        words = turn.get("words")
        if not isinstance(words, list):
            raise ValueError("Diarization turn has no valid words list.")
        for word in words:
            set_timestamp(word, "start_timestamp", float(word["start"]))
            set_timestamp(word, "end_timestamp", float(word["end"]))
    return changed


def project_named_segments(segments: Any) -> list[dict[str, Any]]:
    if not isinstance(segments, list):
        raise ValueError("Named diarization output must contain a JSON list.")

    confirmed_identity_statuses = {
        "matched_persistent_voice_profile",
        "user_confirmed_voice_profile",
        "user_confirmed_profile_claim_conflict",
        "user_confirmed_profile_match_conflict",
        "user_confirmed_name_insufficient_voice",
    }
    visual_sources = {"camera_on_talknet_ranked"}
    voice_identity_statuses = confirmed_identity_statuses
    voice_names_by_speaker: dict[str, set[str]] = {}
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        raw_speaker_id = segment.get("speaker_id")
        speaker_id = (
            raw_speaker_id.strip()
            if isinstance(raw_speaker_id, str) and raw_speaker_id.strip()
            else None
        )
        resolved_name = segment.get("speaker_name")
        if (
            not isinstance(resolved_name, str)
            or not resolved_name.strip()
            or resolved_name.strip() == "Unknown"
            or resolved_name.strip().startswith("Tile_")
            or resolved_name.strip().endswith(("...", "…", "..", "-"))
        ):
            continue
        resolved_name = resolved_name.strip()
        identity_status = segment.get("identity_status")
        has_confirmed_voice = (
            isinstance(identity_status, str)
            and identity_status in voice_identity_statuses
        )
        if has_confirmed_voice and speaker_id is not None:
            voice_names_by_speaker.setdefault(speaker_id, set()).add(resolved_name)
    confirmed_voice_names = {
        speaker_id: next(iter(names))
        for speaker_id, names in voice_names_by_speaker.items()
        if len(names) == 1
    }
    projected = []
    previous_start: float | None = None
    for index, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise ValueError(f"Named segment {index} must be a JSON object.")
        if not all(
            key in segment
            for key in ("start", "end", "text")
        ):
            raise ValueError(
                f"Named segment {index} is missing a required output field."
            )
        if not isinstance(segment["text"], str):
            raise ValueError(f"Named segment {index} has invalid text.")
        start = segment["start"]
        end = segment["end"]
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or not math.isfinite(float(start))
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(float(end))
            or float(end) <= float(start)
        ):
            raise ValueError(f"Named segment {index} has an invalid time range.")
        if previous_start is not None and float(start) < previous_start:
            raise ValueError("Named segments must be in chronological order.")
        previous_start = float(start)
        resolved_name = segment.get("speaker_name")
        resolved_name_is_valid = (
            isinstance(resolved_name, str)
            and resolved_name.strip()
            and resolved_name.strip() != "Unknown"
            and not resolved_name.strip().startswith("Tile_")
            and not resolved_name.strip().endswith(("...", "…", "..", "-"))
        )
        identity_status = segment.get("identity_status")
        speaker_id = segment.get("speaker_id")
        speaker_id = (
            speaker_id.strip()
            if isinstance(speaker_id, str) and speaker_id.strip()
            else None
        )
        mapped_voice_name = (
            confirmed_voice_names.get(speaker_id)
            if speaker_id is not None
            else None
        )
        local_voice_identity = (
            resolved_name_is_valid
            and isinstance(identity_status, str)
            and identity_status in voice_identity_statuses
            and (
                speaker_id is None
                or len(voice_names_by_speaker.get(speaker_id, set())) <= 1
            )
        )
        local_visual_identity = (
            resolved_name_is_valid
            and segment.get("speaker_name_source") in visual_sources
        )
        resolved_speaker_name = "Unknown"
        if mapped_voice_name:
            resolved_speaker_name = mapped_voice_name
        elif local_voice_identity or local_visual_identity:
            resolved_speaker_name = resolved_name.strip()
        projected.append({
            "start": start,
            "end": end,
            "speaker_name": [resolved_speaker_name],
            "text": segment["text"],
        })
    return projected


def project_named_segments_file(
    input_path: Path,
    output_path: Path,
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output JSON paths must be different.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Named segment JSON not found: {input_path}")

    segments = json.loads(input_path.read_text(encoding="utf-8"))
    projected = project_named_segments(segments)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(projected, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def run_pipeline(
    video_path: Path,
    duration_seconds: float | None = None,
    padding_seconds: float = 0.6,
    merge_gap_seconds: float = 0.8,
    face_detection_stride: int = 2,
    recompute_diarization: bool = False,
    voice_identity: bool = False,
    voice_match_only: bool = False,
    output_dir: Path | None = None,
    ocr_engine: str = "paddle",
    easyocr_min_confidence: float | None = None,
) -> Path:
    pipeline_started = time.perf_counter()
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("Duration must be greater than zero.")
    if face_detection_stride < 1:
        raise ValueError("Face detection stride must be at least one.")
    if ocr_engine not in {"paddle", "easyocr"}:
        raise ValueError(f"Unsupported OCR engine: {ocr_engine}")
    if easyocr_min_confidence is not None and (
        not math.isfinite(easyocr_min_confidence)
        or not 0.0 <= easyocr_min_confidence <= 1.0
    ):
        raise ValueError("EasyOCR minimum confidence must be between 0 and 1.")
    if ocr_engine == "paddle" and easyocr_min_confidence is not None:
        raise ValueError(
            "easyocr_min_confidence can only be used with the EasyOCR engine."
        )

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise FileNotFoundError("FFmpeg and ffprobe must both be available on PATH.")
    available_duration = video_duration_seconds(video_path, ffprobe)
    if duration_seconds is None:
        duration_seconds = available_duration
    elif duration_seconds > available_duration:
        raise ValueError(
            f"Requested {duration_seconds:.3f}s but the video is "
            f"{available_duration:.3f}s long."
        )

    talknet_python = EXPERIMENT_ROOT / ".venv-talknet" / "Scripts" / "python.exe"
    if not talknet_python.is_file():
        raise FileNotFoundError(f"TalkNet Python environment not found: {talknet_python}")

    run_dir = _resolve_run_directory(
        video_path,
        duration_seconds,
        output_dir,
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    diarization_path = run_dir / "diarization.json"
    predictions_path = run_dir / "talknet_predictions.json"
    raw_timestamps_path = run_dir / "speaker_timestamps_raw.json"
    speaker_timestamps_path = run_dir / "speaker_timestamps.json"
    named_diarization_path = run_dir / "diarization_named.json"

    print(f"Source video: {video_path}")
    print(
        "Processing full video "
        f"({format_timestamp(duration_seconds)})."
        if duration_seconds == available_duration
        else f"Processing first {duration_seconds:g} seconds "
        f"({format_timestamp(duration_seconds)})."
    )
    print(f"Run output folder: {run_dir}")

    video_stat = video_path.stat()
    diarization: dict[str, Any] | None = None
    if not recompute_diarization and diarization_path.is_file():
        existing_diarization = json.loads(
            diarization_path.read_text(encoding="utf-8")
        )
        existing_video = existing_diarization.get("source_video")
        existing_duration = existing_diarization.get("duration_seconds")
        if (
            isinstance(existing_video, str)
            and Path(existing_video).resolve() == video_path.resolve()
            and isinstance(existing_duration, (int, float))
            and abs(float(existing_duration) - duration_seconds) < 0.001
            and existing_diarization.get("source_video_size_bytes")
            == video_stat.st_size
            and existing_diarization.get("source_video_mtime_ns")
            == video_stat.st_mtime_ns
        ):
            diarization = existing_diarization
            print(f"Reusing audio diarization: {diarization_path}")
            if add_formatted_timestamps(diarization, duration_seconds):
                diarization_path.write_text(
                    json.dumps(diarization, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

    if diarization is None:
        with tempfile.TemporaryDirectory(
            prefix="audio_",
            dir=run_dir,
        ) as temporary_dir:
            audio_path = Path(temporary_dir) / "clip.wav"
            extract_audio(ffmpeg, video_path, audio_path, duration_seconds)
            diarization_started = time.perf_counter()
            diarization = make_diarization(
                audio_path,
                video_path,
                diarization_path,
                duration_seconds,
            )
            diarization["source_video_size_bytes"] = video_stat.st_size
            diarization["source_video_mtime_ns"] = video_stat.st_mtime_ns
            diarization_elapsed = time.perf_counter() - diarization_started
            diarization["processing_seconds"] = round(diarization_elapsed, 3)
            diarization["processing_time"] = format_timestamp(diarization_elapsed)
            add_formatted_timestamps(diarization, duration_seconds)
            diarization_path.write_text(
                json.dumps(diarization, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    talknet_script = (
        EXPERIMENT_ROOT / "diarization" / "run_talknet_speech_windows.py"
    )
    subprocess.run(
        [
            str(talknet_python),
            str(talknet_script),
            "--video",
            str(video_path),
            "--diarization-json",
            str(diarization_path),
            "--duration-seconds",
            str(duration_seconds),
            "--predictions-json",
            str(predictions_path),
            "--timestamps-json",
            str(raw_timestamps_path),
            "--padding-seconds",
            str(padding_seconds),
            "--merge-gap-seconds",
            str(merge_gap_seconds),
            "--face-detection-stride",
            str(face_detection_stride),
        ],
        check=True,
    )

    raw_speaker_intervals = json.loads(
        raw_timestamps_path.read_text(encoding="utf-8")
    )
    if not isinstance(raw_speaker_intervals, list):
        raise ValueError("TalkNet timestamps must contain a JSON list.")

    mapper_ran = bool(raw_speaker_intervals)
    if mapper_ran:
        name_mapper_script = (
            EXPERIMENT_ROOT / "diarization" / "run_fast_paddle_names.py"
        )
        subprocess.run(
            [
                str(talknet_python),
                str(name_mapper_script),
                "--duration-seconds",
                str(duration_seconds),
                "--video",
                str(video_path),
                "--predictions-json",
                str(predictions_path),
                "--timestamps-json",
                str(raw_timestamps_path),
                "--output-json",
                str(speaker_timestamps_path),
                "--ocr-engine",
                ocr_engine,
                *(
                    [
                        "--easyocr-min-confidence",
                        str(easyocr_min_confidence),
                    ]
                    if easyocr_min_confidence is not None
                    else []
                ),
            ],
            check=True,
        )
    else:
        print(
            "TalkNet produced no positive active-speaker intervals; "
            "skipping camera-on name mapping without lowering its threshold."
        )

    webcam_off_script = (
        EXPERIMENT_ROOT / "diarization" / "run_webcam_off_names.py"
    )
    mapping_output_dir = run_dir / "webcam_off_evidence"
    mapping_output_path = run_dir / "diarization_named_with_evidence.json"
    webcam_off_command = [
        str(talknet_python),
        str(webcam_off_script),
        "--video",
        str(video_path),
        "--transcript-json",
        str(diarization_path),
        "--output-dir",
        str(mapping_output_dir),
        "--output-json",
        str(mapping_output_path),
        "--duration-seconds",
        str(duration_seconds),
        "--padding-seconds",
        str(padding_seconds),
        "--merge-gap-seconds",
        str(merge_gap_seconds),
    ]
    if mapper_ran:
        webcam_off_command.extend([
            "--speaker-timestamps-json",
            str(speaker_timestamps_path),
            "--talknet-predictions-json",
            str(predictions_path),
        ])
    if voice_identity:
        webcam_off_command.append("--voice-identity")
    if voice_match_only:
        webcam_off_command.append("--voice-match-only")
    subprocess.run(webcam_off_command, check=True)

    named_segments = json.loads(
        mapping_output_path.read_text(encoding="utf-8")
    )
    final_segments = project_named_segments(named_segments)
    named_diarization_path.write_text(
        json.dumps(final_segments, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Pipeline complete.")
    print(f"Audio diarization: {diarization_path}")
    if mapper_ran:
        print(f"Named visual timestamps: {speaker_timestamps_path}")
    else:
        print("Named visual timestamps: none (no positive TalkNet intervals)")
    print(f"Speaker mapping evidence: {mapping_output_dir}")
    print(f"Named diarization: {named_diarization_path}")
    print(
        "Total pipeline time: "
        f"{format_timestamp(time.perf_counter() - pipeline_started)}"
    )
    return named_diarization_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create audio diarization, rank timestamp-aligned TalkNet face "
            "scores, and map exact face tracks to OCR participant tiles. "
            "Webcam-OFF evidence remains candidate-only; unresolved final "
            "identities are [Unknown]."
        )
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Source video path; required unless projecting existing named segments.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Optional fresh run directory inside Zoho_ASD_Test to keep "
            "recording outputs separate."
        ),
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=None,
        help="Process this many seconds from the beginning (default: full video).",
    )
    parser.add_argument("--padding-seconds", type=float, default=0.6)
    parser.add_argument("--merge-gap-seconds", type=float, default=0.8)
    parser.add_argument(
        "--face-detection-stride",
        type=int,
        default=2,
        help=(
            "Run face detection every N TalkNet frames (default: 2; use 1 "
            "for maximum temporal detail)."
        ),
    )
    parser.add_argument(
        "--ocr-engine",
        choices=("paddle", "easyocr"),
        default="paddle",
        help=(
            "Participant-label OCR backend. PaddleOCR on CPU is the default; "
            "EasyOCR requires CUDA and a validated confidence cutoff to confirm names."
        ),
    )
    parser.add_argument(
        "--easyocr-min-confidence",
        type=float,
        help=(
            "Explicit validated EasyOCR cutoff. Without it, EasyOCR records "
            "candidates but leaves names unresolved."
        ),
    )
    parser.add_argument(
        "--recompute-diarization",
        action="store_true",
        help="Rerun WhisperX/Pyannote instead of reusing a matching diarization JSON.",
    )
    parser.add_argument(
        "--voice-identity",
        action="store_true",
        help=(
            "Enable voice matching and provisional enrollment. Named profile "
            "enrollment requires TalkNet-confirmed visual evidence or explicit "
            "user confirmation."
        ),
    )
    parser.add_argument(
        "--voice-match-only",
        action="store_true",
        help=(
            "Match existing verified voice profiles without creating, "
            "promoting, or overwriting any profiles."
        ),
    )
    parser.add_argument(
        "--project-named-segments-json",
        type=Path,
        help=(
            "Project an existing internal named-segments JSON to the final "
            "four-field schema without rerunning any models."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Output path required with --project-named-segments-json.",
    )
    args = parser.parse_args()
    if args.project_named_segments_json is not None:
        if args.output_json is None:
            parser.error("--output-json is required with --project-named-segments-json.")
        try:
            output_path = project_named_segments_file(
                args.project_named_segments_json,
                args.output_json,
            )
        except (json.JSONDecodeError, ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        print(f"Final named JSON: {output_path}")
        return
    if args.output_json is not None:
        parser.error("--output-json requires --project-named-segments-json.")
    if args.video is None:
        parser.error("--video is required unless --project-named-segments-json is used.")
    if args.voice_identity and args.voice_match_only:
        parser.error("--voice-identity and --voice-match-only are mutually exclusive.")
    if args.duration_seconds is not None and args.duration_seconds <= 0:
        parser.error("--duration-seconds must be greater than zero.")
    if args.padding_seconds < 0:
        parser.error("--padding-seconds cannot be negative.")
    if args.merge_gap_seconds < 0:
        parser.error("--merge-gap-seconds cannot be negative.")
    if args.face_detection_stride < 1:
        parser.error("--face-detection-stride must be at least one.")
    if args.easyocr_min_confidence is not None:
        if args.ocr_engine != "easyocr":
            parser.error("--easyocr-min-confidence requires --ocr-engine easyocr.")
        if (
            not math.isfinite(args.easyocr_min_confidence)
            or not 0.0 <= args.easyocr_min_confidence <= 1.0
        ):
            parser.error("--easyocr-min-confidence must be between 0 and 1.")
    run_pipeline(
        video_path=args.video,
        duration_seconds=args.duration_seconds,
        padding_seconds=args.padding_seconds,
        merge_gap_seconds=args.merge_gap_seconds,
        face_detection_stride=args.face_detection_stride,
        recompute_diarization=args.recompute_diarization,
        voice_identity=args.voice_identity,
        voice_match_only=args.voice_match_only,
        output_dir=args.output_dir,
        ocr_engine=args.ocr_engine,
        easyocr_min_confidence=args.easyocr_min_confidence,
    )



if __name__ == "__main__":
    main()

