from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_executable(name: str) -> str | None:
    resolved = shutil.which(name)
    if resolved:
        return str(Path(resolved).resolve())

    search_roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
        Path.home() / r"AppData\Local\Microsoft\WinGet\Packages",
    ]
    suffix = f"{name}.exe" if os.name == "nt" else name
    for root in search_roots:
        if root.is_dir():
            for candidate in root.rglob(suffix):
                if candidate.is_file():
                    return str(candidate.resolve())
    return None


def run_json(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return json.loads(completed.stdout)


def probe_video(ffprobe: str, video: Path) -> dict[str, Any]:
    return run_json([
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        (
            "format=duration,size,format_name:"
            "stream=index,codec_type,codec_name,width,height,"
            "r_frame_rate,channels,sample_rate,duration"
        ),
        "-of",
        "json",
        str(video),
    ])


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prepare_only(video: Path, output: Path, frame_interval: float) -> dict[str, Any]:
    if not video.is_file():
        raise FileNotFoundError(f"Source video not found: {video}")

    ffmpeg = find_executable("ffmpeg")
    ffprobe = find_executable("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg/FFprobe was not found.")

    probe = probe_video(ffprobe, video)
    streams = probe.get("streams", [])
    video_stream = next(
        (item for item in streams if item.get("codec_type") == "video"),
        None,
    )
    audio_stream = next(
        (item for item in streams if item.get("codec_type") == "audio"),
        None,
    )
    if video_stream is None or audio_stream is None:
        raise RuntimeError("The source must contain both a video and an audio stream.")

    duration = float(probe.get("format", {}).get("duration", 0.0))
    report = {
        "stage": "stage1_preparation",
        "approved": False,
        "processing_started": False,
        "source": {
            "path": str(video),
            "filename": video.name,
            "size_bytes": video.stat().st_size,
            "sha256": sha256_file(video),
            "duration_seconds": duration,
            "video_stream": video_stream,
            "audio_stream": audio_stream,
            "format": probe.get("format", {}),
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version,
            "virtual_environment": str(PROJECT_ROOT / ".venv"),
            "whisperx": package_version("whisperx"),
            "pyannote_audio": package_version("pyannote.audio"),
            "torch": package_version("torch"),
            "torchaudio": package_version("torchaudio"),
            "faster_whisper": package_version("faster-whisper"),
            "opencv": package_version("opencv-python-headless"),
            "pytesseract": package_version("pytesseract"),
            "av": package_version("av"),
            "ffmpeg": ffmpeg,
            "ffprobe": ffprobe,
        },
        "configuration": {
            "frame_sampling_interval_seconds": frame_interval,
            "output_directory": str(output),
            "script": str(Path(__file__).resolve()),
        },
        "processing_gate": {
            "required_flag": "--process-approved",
            "identity_confirmation_gate": "--identity-confirmations",
        },
        "deliverables": [
            "audio_only_diarization.json",
            "webcam_visual_analysis.json",
            "comparison_report.json",
            "speaker_identity_review.json",
            "complete_named_meeting.json",
            "processing.log",
            "frame_evidence_index.json",
            "validation_report.json",
        ],
        "limitations": [
            "Stage 1 inspection does not process audio or video.",
            "No identity has been inferred or confirmed.",
            "GPU availability and cached model usability require runtime validation.",
            "The source video is approximately 1 hour 44 minutes long.",
        ],
    }
    save_json(output / "stage1_preparation.json", report)
    return report


def extract_mono_audio(ffmpeg: str, video: Path, output: Path) -> Path:
    destination = output / "temp" / "source_audio_16k_mono.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ], check=True)
    if destination.stat().st_size == 0:
        raise RuntimeError("Extracted audio is empty.")
    return destination


def process_audio(video: Path, output: Path, hf_token: str | None) -> dict[str, Any]:
    ffmpeg = find_executable("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    ffmpeg_dir = str(Path(ffmpeg).parent)
    if ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(ffmpeg_dir)
    audio = extract_mono_audio(ffmpeg, video, output)

    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "data" / "_model_cache" / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "data" / "_model_cache" / "torch"))

    whisperx = importlib.import_module("whisperx")
    torch = importlib.import_module("torch")
    diarization_module = importlib.import_module("whisperx.diarize")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = whisperx.load_model("base", device, compute_type=compute_type, language="en")
    audio_array = whisperx.load_audio(str(audio))
    transcribed = model.transcribe(audio_array, batch_size=2)
    align_model, align_metadata = whisperx.load_align_model(
        language_code=transcribed["language"],
        device=device,
    )
    aligned = whisperx.align(
        transcribed["segments"],
        align_model,
        align_metadata,
        audio_array,
        device,
        return_char_alignments=False,
    )
    del align_model

    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        for env_path in (PROJECT_ROOT / ".env", PROJECT_ROOT / "env"):
            if not env_path.is_file():
                continue
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() in {
                    "HF_TOKEN",
                    "HUGGINGFACE_TOKEN",
                    "HugginfaceToken",
                }:
                    token = value.strip().strip("'\"")
                    if token:
                        break
            if token:
                break
    pipeline = diarization_module.DiarizationPipeline(
        token=token,
        device=device,
    )
    diarization = pipeline(audio_array)
    aligned = whisperx.assign_word_speakers(diarization, aligned)

    turns: list[dict[str, Any]] = []
    for index, segment in enumerate(aligned.get("segments", []), start=1):
        words = segment.get("words") or []
        if words:
            speaker_ids = sorted({
                str(word["speaker"]) for word in words
                if word.get("speaker")
            })
            overlap = len(speaker_ids) > 1
        else:
            speaker_ids = [str(segment.get("speaker") or "SPEAKER_UNKNOWN")]
            overlap = False
        start = segment.get("start")
        end = segment.get("end")
        turns.append({
            "turn_id": f"TURN_{index:05d}",
            "speaker_id": speaker_ids[0],
            "start": round(float(start), 3) if start is not None else None,
            "end": round(float(end), 3) if end is not None else None,
            "text": str(segment.get("text") or "").strip(),
            "words": words,
            "overlap": overlap,
            "speaker_ids_in_segment": speaker_ids,
        })

    counts: dict[str, int] = {}
    duration_by_speaker: dict[str, float] = {}
    for turn in turns:
        speaker = turn["speaker_id"]
        counts[speaker] = counts.get(speaker, 0) + 1
        if turn["start"] is not None and turn["end"] is not None:
            duration_by_speaker[speaker] = duration_by_speaker.get(speaker, 0.0) + max(
                0.0,
                float(turn["end"]) - float(turn["start"]),
            )

    result = {
        "experiment": "audio_only",
        "source_video": str(video),
        "audio_used": True,
        "video_used": False,
        "model": {
            "transcription": "whisperx/base",
            "diarization": "pyannote/speaker-diarization-community-1",
        },
        "device": device,
        "compute_type": compute_type,
        "speaker_summary": [
            {
                "speaker_id": speaker,
                "turn_count": counts[speaker],
                "speech_duration_seconds": round(duration_by_speaker.get(speaker, 0.0), 3),
            }
            for speaker in sorted(counts)
        ],
        "turns": turns,
        "limitations": [
            "Internal speaker IDs are not real identities.",
            "Overlap assignment depends on actual model alignment.",
            "No visual information was used.",
        ],
    }
    save_json(output / "audio_only_diarization.json", result)
    return result


def process_video(video: Path, output: Path, frame_interval: float) -> dict[str, Any]:
    cv2 = importlib.import_module("cv2")
    pytesseract = importlib.import_module("pytesseract")

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the source video.")

    frame_index = 0
    next_sample = 0.0
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames_dir = output / "frame_evidence"
    frames_dir.mkdir(parents=True, exist_ok=True)
    observations: list[dict[str, Any]] = []
    visual_events: list[dict[str, Any]] = []
    label_map: dict[str, str] = {}
    label_counter = 0

    try:
        while True:
            available, frame = capture.read()
            if not available:
                break
            timestamp = frame_index / fps
            if timestamp + 1e-6 < next_sample:
                frame_index += 1
                continue
            next_sample = timestamp + frame_interval

            frame_name = f"frame_{timestamp:09.3f}.jpg"
            frame_path = frames_dir / frame_name
            cv2.imwrite(str(frame_path), frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            data = pytesseract.image_to_data(
                gray,
                output_type=pytesseract.Output.DICT,
            )
            for text, left, top, width, height, confidence in zip(
                data["text"],
                data["left"],
                data["top"],
                data["width"],
                data["height"],
                data["conf"],
            ):
                label = " ".join(str(text).strip().split())
                try:
                    confidence_value = float(confidence)
                except (TypeError, ValueError):
                    confidence_value = -1.0
                if not label or confidence_value < 40:
                    continue
                if label not in label_map:
                    visual_id = f"VISUAL_PARTICIPANT_{label_counter:02d}"
                    label_counter += 1
                    label_map[label] = visual_id
                observations.append({
                    "timestamp": round(timestamp, 3),
                    "visual_participant_id": label_map[label],
                    "ocr_text": label,
                    "ocr_confidence": round(confidence_value, 2),
                    "bounds": {
                        "x": int(left),
                        "y": int(top),
                        "width": int(width),
                        "height": int(height),
                    },
                    "frame_evidence": frame_name,
                    "identity_status": "UNVERIFIED",
                    "audio_used_for_identity": False,
                })
    finally:
        capture.release()

    result = {
        "experiment": "webcam_visual_analysis",
        "source_video": str(video),
        "video_used": True,
        "audio_used_for_visual_identity": False,
        "frame_sampling_interval_seconds": frame_interval,
        "visual_participants": [
            {
                "visual_participant_id": visual_id,
                "ocr_label_observations": [
                    item["ocr_text"] for item in observations
                    if item["visual_participant_id"] == visual_id
                ],
                "identity_status": "UNKNOWN",
            }
            for visual_id in sorted(set(label_map.values()))
        ],
        "visual_events": visual_events,
        "visual_observations": observations,
        "limitations": [
            "OCR observations are not verified identities.",
            "No face recognition or face-to-voice matching was performed.",
            "Visual sampling does not establish speaking activity.",
        ],
    }
    save_json(output / "webcam_visual_analysis.json", result)
    save_json(output / "frame_evidence_index.json", {
        "frame_interval_seconds": frame_interval,
        "frames": [
            item["frame_evidence"]
            for item in observations
        ],
    })
    return result


def build_review(
    audio: dict[str, Any],
    visual: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    visual_by_text: dict[str, list[dict[str, Any]]] = {}
    for observation in visual.get("visual_observations", []):
        visual_by_text.setdefault(
            str(observation.get("ocr_text") or ""),
            [],
        ).append(observation)

    visual_name_candidates = []
    seen_visual_names = set()
    for text, observations in visual_by_text.items():
        label = " ".join(str(text).strip().split())
        if (
            len(label) < 3
            or len(label) > 80
            or not label[0].isalpha()
            or label.lower() in {"the", "and", "with", "for", "from", "new"}
        ):
            continue
        if label in seen_visual_names:
            continue
        seen_visual_names.add(label)
        visual_name_candidates.append({
            "candidate_name": label,
            "status": "UNVERIFIED",
            "observation_count": len(observations),
            "timestamps": sorted({
                float(item["timestamp"]) for item in observations
            })[:20],
            "evidence_limitations": [
                "OCR text is not linked to an audio speaker.",
                "No face recognition or face-to-voice matching was performed.",
            ],
        })

    speakers = []
    for summary in audio.get("speaker_summary", []):
        speaker_id = summary["speaker_id"]
        turns = [
            turn for turn in audio.get("turns", [])
            if turn["speaker_id"] == speaker_id
        ]
        speakers.append({
            "speaker_id": speaker_id,
            "turn_count": summary["turn_count"],
            "speech_duration_seconds": summary["speech_duration_seconds"],
            "timestamps": [
                {"start": turn["start"], "end": turn["end"]}
                for turn in turns
            ],
            "example_transcripts": [
                turn["text"] for turn in turns[:5] if turn["text"]
            ],
            "candidate_participant_names": [],
            "audio_to_visual_mapping": "NOT_ESTABLISHED",
            "candidate_mapping_note": (
                "OCR names are not associated with this audio speaker."
            ),
            "verification_status": "PENDING",
            "user_decision": None,
        })

    review = {
        "meeting_id": None,
        "source_video": audio["source_video"],
        "speaker_mappings": speakers,
        "global_visual_ocr_candidates": visual_name_candidates,
        "approval_gate": {
            "human_confirmation_required": True,
            "approved": False,
        },
    }
    save_json(output / "speaker_identity_review.json", review)
    return review


def validate_outputs(output: Path) -> dict[str, Any]:
    required = [
        "audio_only_diarization.json",
        "webcam_visual_analysis.json",
        "comparison_report.json",
        "speaker_identity_review.json",
    ]
    missing = [name for name in required if not (output / name).is_file()]
    parsed = {}
    for name in required:
        path = output / name
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                parsed[name] = json.load(handle)

    report = {
        "json_syntax": missing == [],
        "missing_required_files": missing,
        "validated_files": sorted(parsed),
        "source_internal_ids_preserved": bool(
            parsed.get("audio_only_diarization.json", {}).get("turns")
        ),
    }
    save_json(output / "validation_report.json", report)
    return report


def build_complete_named_meeting(
    audio: dict[str, Any],
    confirmations_path: Path,
    output: Path,
) -> dict[str, Any]:
    if not confirmations_path.is_file():
        raise FileNotFoundError(
            f"Human confirmation file not found: {confirmations_path}"
        )
    with confirmations_path.open("r", encoding="utf-8") as handle:
        confirmations = json.load(handle)

    mappings = confirmations.get("speaker_mappings")
    if not isinstance(mappings, dict):
        raise ValueError(
            "Confirmation JSON must contain a speaker_mappings object."
        )

    valid_statuses = {"VERIFIED", "UNCONFIRMED"}
    speakers = {item["speaker_id"] for item in audio["speaker_summary"]}
    unknown_keys = set(mappings) - speakers
    if unknown_keys:
        raise ValueError(
            "Confirmation file references unknown speaker IDs: "
            + ", ".join(sorted(unknown_keys))
        )

    resolved_names: dict[str, str] = {}
    participant_entries: list[dict[str, Any]] = []
    identity_audit: list[dict[str, Any]] = []
    for speaker_id in sorted(speakers):
        decision = mappings.get(speaker_id)
        if not isinstance(decision, dict):
            raise ValueError(
                f"Missing explicit human decision for {speaker_id}"
            )
        status = str(decision.get("status") or "").strip()
        participant = str(decision.get("participant_name") or "").strip()
        if status not in valid_statuses:
            raise ValueError(
                f"Invalid status for {speaker_id}: {status}"
            )
        if status == "VERIFIED":
            if not participant or participant.upper() in {"UNKNOWN", "SPEAKER"}:
                raise ValueError(
                    f"VERIFIED status requires a real participant name for {speaker_id}"
                )
            resolved_names[speaker_id] = participant
            participant_entries.append({
                "participant": participant,
                "identity_status": "VERIFIED",
            })
        else:
            resolved_names[speaker_id] = "UNKNOWN"

        identity_audit.append({
            "speaker_id": speaker_id,
            "participant": resolved_names[speaker_id],
            "identification_status": status,
            "confirmed_by": decision.get("confirmed_by"),
            "confirmed_at": decision.get("confirmed_at"),
            "source_evidence": decision.get("source_evidence", []),
            "turn_count": next(
                (
                    item["turn_count"]
                    for item in audio["speaker_summary"]
                    if item["speaker_id"] == speaker_id
                ),
                0,
            ),
        })

    conversation: list[dict[str, Any]] = []
    for turn in audio["turns"]:
        speaker_id = turn["speaker_id"]
        status = (
            "VERIFIED"
            if mappings[speaker_id]["status"] == "VERIFIED"
            else "UNCONFIRMED"
        )
        conversation.append({
            "start": turn["start"],
            "end": turn["end"],
            "participant": resolved_names[speaker_id],
            "text": turn["text"],
            "identification_status": status,
            "overlap": bool(turn.get("overlap", False)),
        })

    unique_participants = []
    seen = set()
    for entry in participant_entries:
        name = entry["participant"]
        if name not in seen:
            seen.add(name)
            unique_participants.append({
                "participant": name,
                "identity_status": "VERIFIED",
            })
    if any(item["identification_status"] == "UNCONFIRMED"
           for item in identity_audit):
        unique_participants.append({
            "participant": "UNKNOWN",
            "identity_status": "UNCONFIRMED",
        })

    result = {
        "meeting_metadata": {
            "source_video": str(audio["source_video"]),
            "experiment": "webcam_on_vs_audio_only",
            "human_verified": any(
                decision["status"] == "VERIFIED"
                for decision in mappings.values()
            ),
            "identity_decisions_reviewed": True,
            "verified_identity_count": sum(
                decision["status"] == "VERIFIED"
                for decision in mappings.values()
            ),
        },
        "participants": unique_participants,
        "conversation": conversation,
        "identity_audit": identity_audit,
        "processing_metadata": {
            "transcription_model": audio["model"]["transcription"],
            "diarization_model": audio["model"]["diarization"],
            "device": audio["device"],
            "compute_type": audio["compute_type"],
            "confirmation_file": str(confirmations_path),
        },
        "limitations": [
            "Final participant names contain only explicit human confirmations.",
            "UNKNOWN is used for identities that remain unconfirmed.",
        ],
        "warnings": [
            "Internal diarization speaker IDs are retained only in identity_audit.",
        ],
    }
    save_json(output / "complete_named_meeting.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Isolated webcam versus audio-only speaker experiment",
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frame-interval", type=float, default=10.0)
    parser.add_argument("--hf-token")
    parser.add_argument(
        "--process-approved",
        action="store_true",
        help="Explicitly approve execution of Stage 2 audio/video processing.",
    )
    parser.add_argument(
        "--identity-confirmations",
        help="JSON file containing explicit human identity decisions for Stage 3.",
    )
    args = parser.parse_args()

    video = Path(args.video).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.frame_interval <= 0:
        parser.error("--frame-interval must be greater than zero.")

    preparation = prepare_only(video, output, args.frame_interval)

    if not args.process_approved:
        print("[STAGE 1] Preparation complete. Model processing was not started.")
        print(f"[REPORT] {output / 'stage1_preparation.json'}")
        return 0

    if args.identity_confirmations:
        audio_path = output / "audio_only_diarization.json"
        if not audio_path.is_file():
            raise RuntimeError(
                "Stage 2 intermediate audio output is required before the final named JSON."
            )
        with audio_path.open("r", encoding="utf-8") as handle:
            audio = json.load(handle)
        build_complete_named_meeting(
            audio,
            Path(args.identity_confirmations).expanduser().resolve(),
            output,
        )
        validate_outputs(output)
        print("[STAGE 3] Complete named meeting JSON created.")
        return 0

    print("[STAGE 2] Processing approved. Starting isolated experiment.")
    audio = process_audio(video, output, args.hf_token)
    visual = process_video(video, output, args.frame_interval)

    comparison = {
        "source_video": str(video),
        "source_duration_seconds": preparation["source"]["duration_seconds"],
        "audio_duration_seconds": (
            preparation["source"]["audio_stream"].get("duration")
        ),
        "audio_speaker_id_count": len(audio["speaker_summary"]),
        "diarized_turn_count": len(audio["turns"]),
        "turn_count_per_speaker": {
            item["speaker_id"]: item["turn_count"]
            for item in audio["speaker_summary"]
        },
        "visual_participant_slot_count": None,
        "visual_participant_slot_count_limitations": (
            "Automatic OCR labels were not treated as reliable visual participant slots."
        ),
        "unique_ocr_text_count": len({
            item["ocr_text"] for item in visual["visual_observations"]
        }),
        "visual_observation_count": len(visual["visual_observations"]),
        "video_evidence_used_for_human_review": bool(
            visual["visual_observations"]
        ),
    }
    save_json(output / "comparison_report.json", comparison)
    build_review(audio, visual, output)
    validate_outputs(output)
    print("[STAGE 2] Intermediate outputs completed.")
    print("[APPROVAL GATE] Stop and await explicit identity confirmations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
