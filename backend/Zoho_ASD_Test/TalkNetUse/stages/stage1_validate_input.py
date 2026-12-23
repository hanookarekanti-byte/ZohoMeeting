
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import config


def get_video_metadata(video_path):
    """Read video duration, resolution and FPS using ffprobe."""

    ffprobe = shutil.which("ffprobe")

    if not ffprobe:
        raise RuntimeError(
            "ffprobe was not found. Please make sure FFmpeg is installed "
            "and available in PATH."
        )

    command = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate:format=duration",
        "-of", "json",
        str(video_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True
    )

    data = json.loads(result.stdout)

    stream = data["streams"][0]
    duration = float(data["format"]["duration"])

    def parse_fps(value):
        if not value or value == "0/0":
            return None

        numerator, denominator = value.split("/")
        return float(numerator) / float(denominator)

    fps = (
        parse_fps(stream.get("avg_frame_rate"))
        or parse_fps(stream.get("r_frame_rate"))
    )

    return {
        "duration_seconds": duration,
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": fps
    }


def validate_whisperx_json(json_path):
    """Validate the existing WhisperX segments JSON."""

    with open(json_path, "r", encoding="utf-8-sig") as file:
        segments = json.load(file)

    if not isinstance(segments, list):
        raise ValueError("Expected a JSON list containing transcript segments.")

    speaker_counts = Counter()
    errors = []
    warnings = []

    for index, segment in enumerate(segments):

        if not isinstance(segment, dict):
            errors.append(f"Segment {index} is not an object.")
            continue

        required_fields = ["start", "end", "speaker_id", "text"]

        missing = [
            field for field in required_fields
            if field not in segment
        ]

        if missing:
            errors.append(
                f"Segment {index} is missing fields: {missing}"
            )
            continue

        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (TypeError, ValueError):
            errors.append(
                f"Segment {index} has invalid timestamps."
            )
            continue

        if start < 0:
            errors.append(
                f"Segment {index} has a negative start timestamp."
            )

        if end < start:
            errors.append(
                f"Segment {index} ends before it starts."
            )

        speaker_counts[str(segment["speaker_id"])] += 1

        if index > 0:
            previous_start = float(segments[index - 1]["start"])
            if start < previous_start:
                warnings.append(
                    f"Segment {index} is not in chronological order."
                )

    if errors:
        raise ValueError(
            "WhisperX JSON validation failed:\n"
            + "\n".join(errors)
        )

    return {
        "total_segments": len(segments),
        "unique_speakers": len(speaker_counts),
        "speaker_ids": sorted(speaker_counts.keys()),
        "segments_per_speaker": dict(speaker_counts),
        "first_segment_start": (
            min(float(s["start"]) for s in segments)
            if segments else None
        ),
        "last_segment_end": (
            max(float(s["end"]) for s in segments)
            if segments else None
        ),
        "warnings": warnings
    }


def validate_inputs():

    report = {
        "stage": "Stage 1 - Input Validation",
        "status": "FAILED",
        "issues": []
    }

    video_path = config.VIDEO_PATH
    json_path = config.WHISPERX_JSON_PATH

    print("\nChecking video file...")

    if not video_path.is_file():
        report["issues"].append(
            f"Video not found: {video_path}"
        )
    else:
        report["video_path"] = str(video_path)

        try:
            report["video_metadata"] = get_video_metadata(video_path)
            print("Video validation: PASSED")
        except Exception as exc:
            report["issues"].append(
                f"Video metadata error: {exc}"
            )

    print("\nChecking WhisperX JSON...")

    if not json_path.is_file():
        report["issues"].append(
            f"WhisperX JSON not found: {json_path}"
        )
    else:
        report["whisperx_json_path"] = str(json_path)

        try:
            report["whisperx"] = validate_whisperx_json(json_path)
            print("WhisperX JSON validation: PASSED")
        except Exception as exc:
            report["issues"].append(str(exc))

    print("\nChecking PyTorch and GPU...")

    try:
        import torch

        report["gpu"] = {
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            )
        }

    except Exception as exc:
        report["issues"].append(
            f"GPU validation error: {exc}"
        )

    if not report["issues"]:
        report["status"] = "PASSED"

    config.REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        config.REPORT_DIR / "stage1_validation_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    report["report_path"] = str(report_path)

    return report
