from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_ROOT.parent
OUTPUT_DIR = Path(__file__).resolve().parent
VIDEO_PATH = (
    PROJECT_ROOT
    / "data"
    / "recordings"
    / "webcamevideoFolder"
    / "webcameonVideo.mp4"
)
PREDICTIONS_PATH = (
    EXPERIMENT_ROOT / "output" / "predictions" / "talknet_predictions_0_600s.json"
)
TIMESTAMPS_PATH = (
    EXPERIMENT_ROOT / "output" / "timestamps" / "speaker_timestamps_0_600s.json"
)


def load_huggingface_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HugginfaceToken"):
        value = os.environ.get(key)
        if value:
            return value.strip().strip("'\"")

    env_file = PROJECT_ROOT / "env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() in {"HF_TOKEN", "HUGGINGFACE_TOKEN", "HugginfaceToken"}:
                token = value.strip().strip("'\"")
                if token:
                    return token
    return None


def extract_audio(
    ffmpeg: str,
    video_path: Path,
    audio_path: Path,
    duration_seconds: float,
) -> None:
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-t",
            str(duration_seconds),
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
        ],
        check=True,
    )
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg produced an empty audio clip.")


def make_diarization(
    audio_path: Path,
    video_path: Path,
    output_path: Path,
    duration_limit: float,
) -> dict[str, Any]:
    os.environ["HF_HOME"] = str(PROJECT_ROOT / "data" / "_model_cache" / "huggingface")
    os.environ["TORCH_HOME"] = str(PROJECT_ROOT / "data" / "_model_cache" / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    import torch
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    audio = whisperx.load_audio(str(audio_path))
    duration = min(len(audio) / 16000.0, duration_limit)

    print(f"Transcribing {duration:.2f}s on {device} ({compute_type})...")
    model = whisperx.load_model(
        "base",
        device,
        compute_type=compute_type,
        language="en",
    )
    transcription = model.transcribe(audio, batch_size=2)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Aligning word timestamps...")
    align_model, align_metadata = whisperx.load_align_model(
        language_code=transcription["language"],
        device=device,
    )
    aligned = whisperx.align(
        transcription["segments"],
        align_model,
        align_metadata,
        audio,
        device,
        return_char_alignments=False,
    )
    del align_model
    if device == "cuda":
        torch.cuda.empty_cache()

    token = load_huggingface_token()
    print("Running local speaker diarization...")
    diarization_pipeline = DiarizationPipeline(token=token, device=device)
    diarization = diarization_pipeline(audio)
    assigned = whisperx.assign_word_speakers(diarization, aligned)
    del diarization_pipeline

    aligned_words: list[dict[str, Any]] = []
    for segment in assigned.get("segments", []):
        for word in segment.get("words") or []:
            if word.get("start") is None or word.get("end") is None:
                continue
            start = max(0.0, float(word["start"]))
            end = min(duration, float(word["end"]))
            text = str(word.get("word") or "").strip()
            if end <= start or not text:
                continue
            aligned_words.append({
                "speaker_id": str(
                    word.get("speaker")
                    or segment.get("speaker")
                    or "SPEAKER_UNKNOWN"
                ),
                "start": start,
                "end": end,
                "word": text,
            })
    aligned_words.sort(key=lambda word: (word["start"], word["end"]))
    if not aligned_words:
        raise RuntimeError("WhisperX alignment returned no words for the selected clip.")

    grouped_turns: list[dict[str, Any]] = []
    for word in aligned_words:
        current = grouped_turns[-1] if grouped_turns else None
        if (
            current
            and current["speaker_id"] == word["speaker_id"]
            and word["start"] - current["end"] <= 1.0
        ):
            current["words"].append(word)
            current["end"] = max(current["end"], word["end"])
        else:
            grouped_turns.append({
                "speaker_id": word["speaker_id"],
                "start": word["start"],
                "end": word["end"],
                "words": [word],
            })

    turns: list[dict[str, Any]] = []
    speaker_counts: dict[str, int] = {}
    speaker_durations: dict[str, float] = {}
    for index, turn in enumerate(grouped_turns, start=1):
        speaker_id = turn["speaker_id"]
        start = turn["start"]
        end = turn["end"]
        overlaps_other_speaker = any(
            turn["speaker_id"] != other["speaker_id"]
            and start < other["end"]
            and end > other["start"]
            for other in grouped_turns
        )
        turns.append({
            "turn_id": f"TURN_{index:05d}",
            "speaker_id": speaker_id,
            "start": round(start, 3),
            "end": round(end, 3),
            "text": " ".join(word["word"] for word in turn["words"]),
            "words": turn["words"],
            "overlap": overlaps_other_speaker,
            "speaker_ids_in_segment": [speaker_id],
        })
        speaker_counts[speaker_id] = speaker_counts.get(speaker_id, 0) + 1
        speaker_durations[speaker_id] = speaker_durations.get(
            speaker_id,
            0.0,
        ) + end - start

    result = {
        "source_video": str(video_path),
        "source_interval": {
            "start_seconds": 0.0,
            "end_seconds": round(duration, 3),
        },
        "duration_seconds": round(duration, 3),
        "audio_used": True,
        "video_used_for_diarization": False,
        "model": {
            "transcription": "whisperx/base",
            "alignment": "whisperx/english forced alignment",
            "diarization": "pyannote/speaker-diarization-community-1",
            "compute_type": compute_type,
        },
        "device": device,
        "speaker_summary": [
            {
                "speaker_id": speaker_id,
                "turn_count": speaker_counts[speaker_id],
                "speech_duration_seconds": round(speaker_durations[speaker_id], 3),
            }
            for speaker_id in sorted(speaker_counts)
        ],
        "turns": turns,
        "limitations": [
            "Speaker IDs are audio clusters, not verified participant names.",
            "This file is aligned to the first clip-length seconds of the source video.",
            "Word-level timestamps come from forced alignment and may be imperfect.",
        ],
    }
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create aligned speaker-name and audio-diarization JSON files."
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=60.0,
        help="Clip length from the start of the source video (default: 60).",
    )
    args = parser.parse_args()
    if args.duration_seconds <= 0 or args.duration_seconds > 60:
        parser.error("--duration-seconds must be greater than 0 and at most 60.")

    for required in (VIDEO_PATH, PREDICTIONS_PATH, TIMESTAMPS_PATH):
        if not required.is_file():
            raise FileNotFoundError(f"Required input not found: {required}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("FFmpeg is required and was not found on PATH.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    speaker_timestamps_path = OUTPUT_DIR / "speaker_timestamps.json"
    diarization_path = OUTPUT_DIR / "diarization.json"
    ocr_python = EXPERIMENT_ROOT / ".venv-talknet" / "Scripts" / "python.exe"
    ocr_script = OUTPUT_DIR / "run_fast_paddle_names.py"
    if not ocr_python.is_file():
        raise FileNotFoundError(
            f"PaddleOCR environment not found: {ocr_python}"
        )
    subprocess.run(
        [
            str(ocr_python),
            str(ocr_script),
            "--duration-seconds",
            str(args.duration_seconds),
        ],
        check=True,
    )
    named_result = json.loads(
        speaker_timestamps_path.read_text(encoding="utf-8")
    )

    with tempfile.TemporaryDirectory(
        prefix="diarization_",
        dir=OUTPUT_DIR,
    ) as temporary_directory:
        audio_path = Path(temporary_directory) / "clip.wav"
        extract_audio(ffmpeg, VIDEO_PATH, audio_path, args.duration_seconds)
        diarization_started = time.perf_counter()
        diarization_result = make_diarization(
            audio_path,
            VIDEO_PATH,
            diarization_path,
            args.duration_seconds,
        )
        diarization_result["processing_seconds"] = round(
            time.perf_counter() - diarization_started,
            3,
        )
        diarization_path.write_text(
            json.dumps(diarization_result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print(
        f"Created {len(named_result['speaker_intervals'])} named intervals and "
        f"{len(named_result['unresolved_intervals'])} unresolved intervals."
    )
    print(f"Speaker timestamps: {speaker_timestamps_path}")
    print(f"Audio diarization: {diarization_path}")


if __name__ == "__main__":
    main()
