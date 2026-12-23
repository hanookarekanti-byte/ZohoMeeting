import argparse
import importlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
SHARED_MODEL_CACHE_DIR = Path(
    os.environ.get("PADDLE_PDX_CACHE_HOME", "").strip()
    or Path.home() / ".paddlex"
).expanduser().resolve()


def _participant_ocr_python(talknetuse_dir: Path) -> Path:
    configured = os.environ.get("ZOHOMEETINGIQ_WEBCAMOFF_PYTHON", "").strip()
    if configured:
        interpreter = Path(configured).expanduser()
    else:
        environment_dir = (
            talknetuse_dir.resolve().parent
            / "webcamoff"
            / ".venv"
        )
        interpreter_name = "python.exe" if os.name == "nt" else "python"
        binary_dir = "Scripts" if os.name == "nt" else "bin"
        candidate = environment_dir / binary_dir / interpreter_name
        interpreter = candidate if candidate.is_file() else Path(sys.executable)
    if not interpreter.is_file():
        raise FileNotFoundError(
            "PaddleOCR interpreter not found: {}".format(interpreter)
        )
    return interpreter.resolve()


def _run_participant_ocr(
    talknetuse_dir: Path,
    video_path: Path,
    start_seconds: float,
    end_seconds: float,
    output_file: Path,
    talknet_report_path: Path,
    track_ids: set[str],
    sample_times: list[float],
    track_ids_by_time: dict[float, set[str]],
) -> Path:
    script_path = talknetuse_dir / "extract_participant_names.py"
    if not script_path.is_file():
        raise FileNotFoundError(
            "Participant OCR script not found: {}".format(script_path)
        )
    request_path = output_file.with_name("participant_names_request.json")
    request = {
        "video_path": str(video_path),
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "output_file": str(output_file),
        "talknet_report_path": str(talknet_report_path),
        "track_ids": sorted(track_ids),
        "sample_times": sample_times,
        "track_ids_by_time": {
            str(timestamp): sorted(candidate_ids)
            for timestamp, candidate_ids in track_ids_by_time.items()
        },
    }
    request_path.write_text(
        json.dumps(request, ensure_ascii=False),
        encoding="utf-8",
    )
    child_env = os.environ.copy()
    child_env["PADDLE_PDX_CACHE_HOME"] = str(SHARED_MODEL_CACHE_DIR)
    try:
        subprocess.run(
            [
                str(_participant_ocr_python(talknetuse_dir)),
                str(script_path),
                "--request-json",
                str(request_path),
            ],
            cwd=str(talknetuse_dir),
            check=True,
            env=child_env,
        )
    except subprocess.CalledProcessError as error:
        if (error.returncode & 0xFFFFFFFF) != 0xC0000005:
            raise
        output_file.write_text("[]", encoding="utf-8")
        print(
            "[WARNING] PaddleOCR participant process crashed with Windows "
            "access violation (0xC0000005); continuing without OCR names.",
            flush=True,
        )
    finally:
        request_path.unlink(missing_ok=True)
    if not output_file.is_file():
        raise RuntimeError(
            "Participant OCR completed without creating {}".format(output_file)
        )
    return output_file


def _read_segments(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    segments = data.get("turns") if isinstance(data, dict) else data
    if not isinstance(segments, list) or not segments:
        raise ValueError("Diarization JSON must contain a non-empty turns list.")
    required = {"start", "end", "speaker_id", "text"}
    for index, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict) or not required.issubset(segment):
            raise ValueError(
                "Diarization turn {} is missing required fields.".format(index)
            )
    return segments


def _build_identity_evidence(segments, talknet_report, ocr_samples):
    stage6 = importlib.import_module(
        "stages.stage6_build_final_transcript"
    )
    associate_names = stage6._associate_names
    segment_ocr_name = stage6._segment_ocr_name
    speaker_name_consensus = stage6._speaker_name_consensus
    segment_track_evidence = stage6.segment_track_evidence
    speaker_track_mapping = stage6.speaker_track_mapping

    frames = talknet_report["frames"]
    track_names = associate_names(frames, ocr_samples)
    evidence = segment_track_evidence(segments, frames)
    segment_names = [
        segment_ocr_name(item, ocr_samples, track_names.values())
        for item in evidence
    ]
    speaker_names = speaker_name_consensus(
        segments,
        evidence,
        [
            name
            if item["selected_track_id"] == name_track_id
            else None
            for item, (name, name_track_id) in zip(evidence, segment_names)
        ],
    )
    turns = []
    for segment, item, (segment_name, name_track_id) in zip(
        segments,
        evidence,
        segment_names,
    ):
        speaker_id = str(segment.get("speaker_id") or "SPEAKER_UNKNOWN")
        consensus_name = speaker_names.get(speaker_id)
        resolved_name = consensus_name or segment_name or "Unknown"
        turns.append({
            "start": segment["start"],
            "end": segment["end"],
            "speaker_id": speaker_id,
            "speaker_name": resolved_name,
            "speaker_name_source": (
                "speaker_consensus"
                if consensus_name
                else "segment_ocr"
                if segment_name
                else "unresolved"
            ),
            "selected_track_id": item["selected_track_id"],
            "name_track_id": name_track_id,
            "best_mean_score": item["best_mean_score"],
            "best_observation_count": item["best_observation_count"],
        })

    return {
        "speaker_name_mapping": speaker_names,
        "speaker_track_mapping": speaker_track_mapping(segments, frames),
        "track_name_mapping": track_names,
        "track_name_confidence_mapping": _track_name_confidence_mapping(
            track_names,
            ocr_samples,
            stage6.normalize_name_text,
        ),
        "turns": turns,
    }


def _track_name_confidence_mapping(track_names, ocr_samples, normalize_name_text):
    confidences = {}
    for sample in ocr_samples:
        for detection in sample.get("detections", []):
            track_id = detection.get("track_id")
            if track_id is None:
                continue
            track_id = str(track_id)
            name = track_names.get(track_id)
            if (
                not name
                or normalize_name_text(detection.get("text", "")) != name
            ):
                continue
            try:
                confidence = float(detection.get("confidence", 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(confidence):
                confidences[track_id] = max(
                    confidence,
                    confidences.get(track_id, 0.0),
                )
    return {
        track_id: {
            "name": name,
            "best_confidence": confidences.get(track_id, 0.0),
        }
        for track_id, name in track_names.items()
    }


def run_evidence(
    talknetuse_dir: Path,
    video_path: Path,
    diarization_path: Path,
    output_dir: Path,
    start_seconds: float,
    end_seconds: float,
) -> Path:
    talknetuse_dir = talknetuse_dir.resolve()
    video_path = video_path.resolve()
    diarization_path = diarization_path.resolve()
    output_dir = output_dir.resolve()
    if not talknetuse_dir.is_dir():
        raise FileNotFoundError("TalkNetUse source folder not found.")
    if not video_path.is_file():
        raise FileNotFoundError("Video file not found: {}".format(video_path))
    if not diarization_path.is_file():
        raise FileNotFoundError(
            "Diarization JSON not found: {}".format(diarization_path)
        )
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Require 0 <= start < end for TalkNet evidence.")

    output_dir.mkdir(parents=True, exist_ok=True)
    segments_path = output_dir / "whisperx_segments.json"
    segments = _read_segments(diarization_path)
    segments_path.write_text(
        json.dumps(segments, ensure_ascii=False),
        encoding="utf-8",
    )

    sys.path.insert(0, str(talknetuse_dir))
    config = importlib.import_module("config")

    project_output = output_dir / "talknetuse_evidence"
    config.VIDEO_PATH = video_path
    config.WHISPERX_JSON_PATH = segments_path
    config.OUTPUT_ROOT_DIR = project_output
    config.OUTPUT_DIR = project_output / video_path.stem
    config.REPORT_DIR = config.OUTPUT_DIR / "reports"
    config.MODEL_CACHE_DIR = project_output / "models"
    config.PADDLE_PDX_CACHE_HOME = SHARED_MODEL_CACHE_DIR

    validate_inputs = importlib.import_module(
        "stages.stage1_validate_input"
    ).validate_inputs
    select_segments = importlib.import_module(
        "stages.stage2_select_segments"
    ).select_segments
    run_talknet = importlib.import_module(
        "stages.stage5_talknet_inference"
    ).run_talknet
    segment_track_ocr_targets = importlib.import_module(
        "stages.stage6_build_final_transcript"
    ).segment_track_ocr_targets

    validation = validate_inputs()
    if validation["status"] != "PASSED":
        raise RuntimeError("TalkNetUse input validation failed.")
    video_duration = float(
        validation["video_metadata"]["duration_seconds"]
    )
    selected_end = min(end_seconds, video_duration)
    if selected_end <= start_seconds:
        raise ValueError("TalkNet evidence window does not overlap the video.")

    select_segments(
        start_time=str(start_seconds),
        end_time=str(selected_end),
    )

    selected_segments_path = (
        config.OUTPUT_DIR / "working" / "selected_segments.json"
    )
    selected_segments = json.loads(
        selected_segments_path.read_text(encoding="utf-8-sig")
    )
    run_id = "{}_{}".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        len(selected_segments),
    )
    print(
        "Using TalkNet's own face detection and tracking; "
        "skipping the standalone TalkNetUse face-detection/tracking stages."
    )
    talknet_report_path = run_talknet(
        video_path,
        start_seconds,
        selected_end,
        run_id,
        in_memory_threshold=0,
    )
    talknet_report = json.loads(
        talknet_report_path.read_text(encoding="utf-8-sig")
    )
    track_ids_by_time = segment_track_ocr_targets(
        selected_segments,
        talknet_report["frames"],
    )
    sample_times = list(track_ids_by_time)
    track_ids = {
        track_id
        for candidate_ids in track_ids_by_time.values()
        for track_id in candidate_ids
    }
    participant_names_path = _run_participant_ocr(
        talknetuse_dir,
        video_path,
        start_seconds,
        selected_end,
        config.OUTPUT_DIR / "working" / "participant_names.json",
        talknet_report_path,
        track_ids,
        sample_times,
        track_ids_by_time,
    )
    ocr_samples = json.loads(
        participant_names_path.read_text(encoding="utf-8-sig")
    )

    result = _build_identity_evidence(
        selected_segments,
        talknet_report,
        ocr_samples,
    )
    result.update({
        "source_video": str(video_path),
        "source_diarization": str(diarization_path),
        "analysis_scope": {
            "start_seconds": start_seconds,
            "end_seconds": selected_end,
            "selected_turn_count": len(selected_segments),
        },
        "final_transcript_used": False,
    })
    output_path = output_dir / "talknet_speaker_identity_evidence.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate TalkNet identity evidence without a transcript output."
    )
    parser.add_argument("--talknetuse-dir", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--diarization", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start", required=True, type=float)
    parser.add_argument("--end", required=True, type=float)
    args = parser.parse_args(argv)
    output = run_evidence(
        args.talknetuse_dir,
        args.video,
        args.diarization,
        args.output_dir,
        args.start,
        args.end,
    )
    print("TalkNet identity evidence:", output)


if __name__ == "__main__":
    main()
