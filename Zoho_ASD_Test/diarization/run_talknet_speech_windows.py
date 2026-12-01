from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from diarization.time_format import format_timestamp


TALKNET_DIR = EXPERIMENT_ROOT / "model" / "fast-asd" / "talknet"
WORK_ROOT = EXPERIMENT_ROOT / "output" / "talknet_speech_windows"
MAX_GAP_SECONDS = 0.3
MIN_SEGMENT_SECONDS = 0.4


def _merge_ranges(
    ranges: list[tuple[float, float]],
    max_gap_seconds: float,
) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1] + max_gap_seconds:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
    return merged


def build_speech_windows(
    diarization: dict[str, Any],
    duration_seconds: float,
    padding_seconds: float = 0.6,
    merge_gap_seconds: float = 0.8,
) -> list[dict[str, Any]]:
    if duration_seconds <= 0 or padding_seconds < 0 or merge_gap_seconds < 0:
        raise ValueError("Duration must be positive; padding and merge gap cannot be negative.")

    speech_ranges: list[tuple[float, float]] = []
    for turn in diarization.get("turns", []):
        words = turn.get("words")
        if not isinstance(words, list):
            raise ValueError(f"{turn.get('turn_id', 'Turn')} has invalid word data.")
        for word in words:
            start = max(0.0, float(word["start"]))
            end = min(duration_seconds, float(word["end"]))
            if end > start:
                speech_ranges.append((start, end))

    if not speech_ranges:
        raise RuntimeError("Audio diarization produced no timed words to guide TalkNet.")

    speech_ranges = _merge_ranges(speech_ranges, merge_gap_seconds)
    padded_ranges = [
        (
            max(0.0, start - padding_seconds),
            min(duration_seconds, end + padding_seconds),
        )
        for start, end in speech_ranges
    ]
    padded_ranges = _merge_ranges(padded_ranges, 0.0)
    return [
        {
            "start_seconds": start,
            "end_seconds": end,
            "start_timestamp": format_timestamp(start),
            "end_timestamp": format_timestamp(end),
        }
        for start, end in padded_ranges
        if end > start
    ]


def extract_speaker_intervals(
    frames: list[dict[str, Any]],
    source_fps: float,
) -> list[dict[str, Any]]:
    if source_fps <= 0:
        raise ValueError("Source FPS must be positive.")

    track_frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        frame_number = int(frame["frame_number"])
        timestamp = float(frame["timestamp_seconds"])
        for face in frame.get("faces", []):
            if face.get("speaking") is True:
                track_frames[int(face["track_id"])].append({
                    "frame_number": frame_number,
                    "timestamp": timestamp,
                    "raw_score": float(face["raw_score"]),
                })

    max_gap_frames = round(MAX_GAP_SECONDS * source_fps)
    intervals: list[dict[str, Any]] = []
    for track_id, records in track_frames.items():
        records.sort(key=lambda item: item["frame_number"])
        segments: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for record in records:
            if current and (
                record["frame_number"] - current[-1]["frame_number"]
                > max_gap_frames + 1
            ):
                segments.append(current)
                current = []
            current.append(record)
        if current:
            segments.append(current)

        for segment in segments:
            start = segment[0]["timestamp"]
            end = segment[-1]["timestamp"] + 1.0 / source_fps
            if end - start < MIN_SEGMENT_SECONDS:
                continue
            scores = [record["raw_score"] for record in segment]
            intervals.append({
                "track_id": track_id,
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "start_timestamp": format_timestamp(start),
                "end_timestamp": format_timestamp(end),
                "duration_seconds": round(end - start, 3),
                "duration_timestamp": format_timestamp(end - start),
                "predicted_frames": len(segment),
                "mean_raw_score": round(sum(scores) / len(scores), 3),
                "max_raw_score": round(max(scores), 3),
                "raw_score_available": True,
                "raw_score_semantics": (
                    "TalkNet ensemble score; existing classifier uses "
                    "speaking=true for scores >= 0."
                ),
            })

    return sorted(
        intervals,
        key=lambda item: (item["start_seconds"], item["track_id"]),
    )


def _configure_talknet_workdir(demo_talknet: Any, work_dir: Path) -> None:
    demo_talknet.save_path = str(work_dir)
    demo_talknet.pyaviPath = str(work_dir / "pyavi")
    demo_talknet.pyframesPath = str(work_dir / "pyframes")
    demo_talknet.pyworkPath = str(work_dir / "pywork")
    demo_talknet.pycropPath = str(work_dir / "pycrop")
    demo_talknet.videoFilePath = str(work_dir / "pyavi" / "video.avi")
    demo_talknet.audioFilePath = str(work_dir / "pyavi" / "audio.wav")


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def run_windows(
    video_path: Path,
    diarization_path: Path,
    duration_seconds: float,
    predictions_path: Path,
    timestamps_path: Path,
    padding_seconds: float = 0.6,
    merge_gap_seconds: float = 0.8,
    face_detection_stride: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if not diarization_path.is_file():
        raise FileNotFoundError(f"Audio diarization not found: {diarization_path}")
    if face_detection_stride < 1:
        raise ValueError("Face detection stride must be at least one.")
    if not (TALKNET_DIR / "pretrain_TalkSet.model").is_file():
        raise FileNotFoundError("TalkNet checkpoint is missing.")
    if not (
        TALKNET_DIR / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
    ).is_file():
        raise FileNotFoundError("S3FD face-detection checkpoint is missing.")

    diarization = json.loads(diarization_path.read_text(encoding="utf-8"))
    windows = build_speech_windows(
        diarization,
        duration_seconds,
        padding_seconds,
        merge_gap_seconds,
    )
    video_stat = video_path.stat()
    diarization_stat = diarization_path.stat()
    talknet_stat = (TALKNET_DIR / "pretrain_TalkSet.model").stat()
    face_detector_stat = (
        TALKNET_DIR / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
    ).stat()
    checkpoint_key = hashlib.sha256(
        json.dumps(
            {
                "checkpoint_schema": 1,
                "video": str(video_path.resolve()),
                "video_size": video_stat.st_size,
                "video_mtime_ns": video_stat.st_mtime_ns,
                "diarization_size": diarization_stat.st_size,
                "diarization_mtime_ns": diarization_stat.st_mtime_ns,
                "talknet_size": talknet_stat.st_size,
                "talknet_mtime_ns": talknet_stat.st_mtime_ns,
                "face_detector_size": face_detector_stat.st_size,
                "face_detector_mtime_ns": face_detector_stat.st_mtime_ns,
                "duration_seconds": duration_seconds,
                "padding_seconds": padding_seconds,
                "merge_gap_seconds": merge_gap_seconds,
                "face_detection_stride": face_detection_stride,
                "windows": windows,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    checkpoint_dir = (
        predictions_path.parent
        / f".{predictions_path.stem}.progress"
        / checkpoint_key
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        checkpoint_dir / "manifest.json",
        {
            "video": str(video_path.resolve()),
            "duration_seconds": duration_seconds,
            "duration_timestamp": format_timestamp(duration_seconds),
            "face_detection_stride": face_detection_stride,
            "speech_windows": windows,
        },
    )

    import cv2
    import torch

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if source_fps <= 0:
        raise RuntimeError("Could not determine source video FPS.")
    if not torch.cuda.is_available():
        raise RuntimeError("TalkNet speech-window processing requires CUDA.")
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    original_directory = Path.cwd()
    if str(TALKNET_DIR) not in sys.path:
        sys.path.insert(0, str(TALKNET_DIR))
    os.chdir(TALKNET_DIR)
    try:
        import demoTalkNet

        print("Loading TalkNet and S3FD...")
        model, detector = demoTalkNet.setup()
        all_frames: dict[int, dict[str, Any]] = {}
        next_track_id = 0
        started = time.perf_counter()

        for window_index, window in enumerate(windows):
            window_checkpoint = checkpoint_dir / f"window_{window_index:04d}.json"
            if window_checkpoint.is_file():
                window_records = json.loads(
                    window_checkpoint.read_text(encoding="utf-8")
                )
                if not isinstance(window_records, list):
                    raise ValueError(f"Invalid TalkNet checkpoint: {window_checkpoint}")
                print(
                    f"Reusing completed TalkNet window "
                    f"{window_index + 1}/{len(windows)}."
                )
            else:
                start = window["start_seconds"]
                end = window["end_seconds"]
                print(
                    f"TalkNet window {window_index + 1}/{len(windows)}: "
                    f"{format_timestamp(start)}-{format_timestamp(end)}"
                )
                with tempfile.TemporaryDirectory(
                    prefix=f"window_{window_index:03d}_",
                    dir=WORK_ROOT,
                ) as temporary_directory:
                    work_dir = Path(temporary_directory)
                    _configure_talknet_workdir(demoTalkNet, work_dir)
                    window_frames = demoTalkNet.main(
                        model,
                        detector,
                        str(video_path),
                        start_seconds=start,
                        end_seconds=end,
                        return_visualization=False,
                        in_memory_threshold=0,
                        face_detection_stride=face_detection_stride,
                    )

                track_ids: dict[int, int] = {}
                window_frames_by_number: dict[int, dict[str, Any]] = {}
                for frame in window_frames:
                    frame_number = int(frame["frame_number"])
                    timestamp = frame_number / source_fps
                    if (
                        timestamp < start - 1.0 / source_fps
                        or timestamp > end + 1.0 / source_fps
                    ):
                        continue
                    output_frame = window_frames_by_number.setdefault(
                        frame_number,
                        {
                            "frame_number": frame_number,
                            "timestamp_seconds": round(timestamp, 3),
                            "timestamp": format_timestamp(timestamp),
                            "faces": [],
                        },
                    )
                    for face in frame.get("faces", []):
                        local_track_id = int(face["track_id"])
                        if local_track_id not in track_ids:
                            track_ids[local_track_id] = next_track_id
                            next_track_id += 1
                        output_frame["faces"].append({
                            "track_id": track_ids[local_track_id],
                            "raw_score": float(face["raw_score"]),
                            "speaking": bool(face["speaking"]),
                            "x1": int(face["x1"]),
                            "y1": int(face["y1"]),
                            "x2": int(face["x2"]),
                            "y2": int(face["y2"]),
                        })

                window_records = [
                    window_frames_by_number[number]
                    for number in sorted(window_frames_by_number)
                ]
                _write_json_atomic(window_checkpoint, window_records)
                del window_frames
                gc.collect()

            for frame in window_records:
                frame_number = int(frame["frame_number"])
                output_frame = all_frames.setdefault(
                    frame_number,
                    {
                        "frame_number": frame_number,
                        "timestamp_seconds": float(frame["timestamp_seconds"]),
                        "timestamp": frame.get(
                            "timestamp",
                            format_timestamp(float(frame["timestamp_seconds"])),
                        ),
                        "faces": [],
                    },
                )
                output_frame["faces"].extend(frame.get("faces", []))
                for face in frame.get("faces", []):
                    next_track_id = max(
                        next_track_id,
                        int(face["track_id"]) + 1,
                    )

        frames = [all_frames[number] for number in sorted(all_frames)]
        if not frames:
            raise RuntimeError("TalkNet returned no frames for the speech windows.")

        processing_seconds = time.perf_counter() - started
        prediction_data = {
            "video": str(video_path),
            "start_seconds": 0.0,
            "end_seconds": duration_seconds,
            "start_timestamp": format_timestamp(0),
            "end_timestamp": format_timestamp(duration_seconds),
            "source_fps": source_fps,
            "face_detection_stride": face_detection_stride,
            "gpu": torch.cuda.get_device_name(0),
            "processing_seconds": round(processing_seconds, 3),
            "processing_time": format_timestamp(processing_seconds),
            "speech_windows": windows,
            "frames": frames,
        }
        intervals = extract_speaker_intervals(frames, source_fps)
    finally:
        os.chdir(original_directory)

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text(
        json.dumps(prediction_data, indent=2),
        encoding="utf-8",
    )
    timestamps_path.parent.mkdir(parents=True, exist_ok=True)
    timestamps_path.write_text(
        json.dumps(intervals, indent=2),
        encoding="utf-8",
    )
    processed_seconds = sum(
        window["end_seconds"] - window["start_seconds"] for window in windows
    )
    print(
        f"TalkNet processed {processed_seconds:.2f}s across {len(windows)} "
        f"speech windows; found {len(intervals)} intervals."
    )
    print(f"TalkNet processing time: {prediction_data['processing_time']}.")
    print(f"Predictions: {predictions_path}")
    print(f"Raw speaker timestamps: {timestamps_path}")
    return prediction_data, intervals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TalkNet only over speech windows from audio diarization."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--diarization-json", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--predictions-json", type=Path, required=True)
    parser.add_argument("--timestamps-json", type=Path, required=True)
    parser.add_argument("--padding-seconds", type=float, default=0.6)
    parser.add_argument("--merge-gap-seconds", type=float, default=0.8)
    parser.add_argument("--face-detection-stride", type=int, default=2)
    args = parser.parse_args()
    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be greater than zero.")
    run_windows(
        video_path=args.video,
        diarization_path=args.diarization_json,
        duration_seconds=args.duration_seconds,
        predictions_path=args.predictions_json,
        timestamps_path=args.timestamps_json,
        padding_seconds=args.padding_seconds,
        merge_gap_seconds=args.merge_gap_seconds,
        face_detection_stride=args.face_detection_stride,
    )


if __name__ == "__main__":
    main()
