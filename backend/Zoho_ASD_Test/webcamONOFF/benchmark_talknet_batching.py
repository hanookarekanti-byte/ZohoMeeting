"""Isolated TalkNet scoring benchmark using artifacts from a completed run.

This experiment does not modify the production TalkNet or pipeline modules.
It replays the existing per-track audio/video crops with batch size 1 and a
larger inference batch size, then compares both results with the saved scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
ZOHO_ROOT = SCRIPT_DIR.parent
TALKNET_REPO = ZOHO_ROOT / "model" / "fast-asd" / "talknet"
OUTPUT_ROOT = SCRIPT_DIR / "output" / "talknet_batching_experiments"
DURATION_SET = (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6)
UNIQUE_DURATIONS = tuple(dict.fromkeys(DURATION_SET))


class _ExperimentLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8", buffering=1)

    def write(self, message: str) -> None:
        line = "{} {}".format(datetime.now().astimezone().isoformat(), message)
        print(line, flush=True)
        self._file.write(line + "\n")

    def close(self) -> None:
        self._file.close()


def _read_logged_timings(log_path: Path) -> dict[str, float]:
    stage_pattern = re.compile(
        r"\[(?P<stage>[A-Za-z0-9_]+)\] completed in "
        r"(?P<seconds>\d+(?:\.\d+)?)s"
    )
    talknet_pattern = re.compile(
        r"\[talknet_identity\] (?P<stage>[^]]+?) in "
        r"(?P<seconds>\d+(?:\.\d+)?) seconds\."
    )
    timings: dict[str, float] = {}
    with log_path.open("r", encoding="utf-8-sig", errors="replace") as log_file:
        for line in log_file:
            match = stage_pattern.search(line)
            if match:
                timings[match.group("stage")] = float(match.group("seconds"))
                continue
            match = talknet_pattern.search(line)
            if match:
                timings[match.group("stage")] = float(match.group("seconds"))
    return timings


def _locate_artifacts(run_log: Path) -> tuple[Path, Path, Path, list[Path]]:
    run_output_dir = run_log.parent
    talknet_runs_root = (
        run_output_dir
        / "identity_evidence"
        / "talknetuse_evidence"
        / "original"
        / "talknet_runs"
    )
    crop_dirs = sorted(talknet_runs_root.glob("*/pycrop"))
    if len(crop_dirs) != 1:
        raise FileNotFoundError(
            "Expected exactly one TalkNet pycrop directory under {}; found {}."
            .format(talknet_runs_root, len(crop_dirs))
        )

    talknet_run_dir = crop_dirs[0].parent
    crop_dir = crop_dirs[0]
    score_path = talknet_run_dir / "pywork" / "scores.pckl"
    if not score_path.is_file():
        raise FileNotFoundError(
            "Saved TalkNet baseline scores not found: {}".format(score_path)
        )
    track_files = sorted(crop_dir.glob("*.avi"))
    if not track_files:
        raise FileNotFoundError(
            "No TalkNet face-track AVI files found in {}".format(crop_dir)
        )
    return talknet_run_dir, crop_dir, score_path, track_files


def _load_baseline_scores(path: Path) -> list[Any]:
    # This pickle is generated locally by TalkNet in the run selected by --run-log.
    with path.open("rb") as score_file:
        scores = pickle.load(score_file)
    if not isinstance(scores, list):
        raise ValueError("Saved TalkNet scores must contain a list.")
    return scores


def _load_track_features(audio_path: Path, video_path: Path):
    import cv2
    import numpy as np
    from scipy.io import wavfile
    import python_speech_features

    if not audio_path.is_file():
        raise FileNotFoundError("Matching track WAV not found: {}".format(audio_path))

    _, audio = wavfile.read(str(audio_path))
    audio_features = python_speech_features.mfcc(
        audio,
        16000,
        numcep=13,
        winlen=0.025,
        winstep=0.010,
    )

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise RuntimeError("Could not open face-track video: {}".format(video_path))
    video_features = []
    try:
        while True:
            success, frame = video.read()
            if not success:
                break
            face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face = cv2.resize(face, (224, 224))
            face = face[56:168, 56:168]
            video_features.append(face)
    finally:
        video.release()

    if not video_features:
        raise ValueError("Face-track video contains no frames: {}".format(video_path))

    video_features = np.asarray(video_features)
    length = min(
        (audio_features.shape[0] - audio_features.shape[0] % 4) / 100,
        video_features.shape[0] / 25,
    )
    audio_features = audio_features[: int(round(length * 100)), :]
    video_features = video_features[: int(round(length * 25)), :, :]
    if length <= 0 or not len(audio_features) or not len(video_features):
        raise ValueError("Track has no aligned audio/video frames: {}".format(video_path))
    return audio_features, video_features, length


def _score_batch(model, audio_chunks, video_chunks):
    import numpy as np
    import torch

    audio_batch = torch.from_numpy(np.stack(audio_chunks)).float().to(model.device)
    video_batch = torch.from_numpy(np.stack(video_chunks)).float().to(model.device)
    with torch.no_grad():
        audio_embed = model.model.forward_audio_frontend(audio_batch)
        video_embed = model.model.forward_visual_frontend(video_batch)
        audio_embed, video_embed = model.model.forward_cross_attention(
            audio_embed,
            video_embed,
        )
        output = model.model.forward_audio_visual_backend(
            audio_embed,
            video_embed,
        )
        scores = model.lossAV.forward(output, labels=None)

    expected_score_count = len(video_chunks) * video_batch.shape[1]
    scores = np.asarray(scores)
    if scores.size != expected_score_count:
        raise RuntimeError(
            "TalkNet returned {} scores for a batch expected to contain {} "
            "frame scores.".format(scores.size, expected_score_count)
        )
    return scores.reshape(len(video_chunks), video_batch.shape[1])


def _score_track(model, audio_features, video_features, length: float, batch_size: int):
    import numpy as np

    scores_by_duration: dict[int, np.ndarray] = {}
    for duration in UNIQUE_DURATIONS:
        window_count = int(math.ceil(length / duration))
        windows: list[np.ndarray | None] = [None] * window_count
        next_window = 0

        while next_window < window_count:
            first_audio_start = next_window * duration * 100
            first_video_start = next_window * duration * 25
            first_audio = audio_features[
                first_audio_start : (next_window + 1) * duration * 100, :
            ]
            first_video = video_features[
                first_video_start : (next_window + 1) * duration * 25, :, :
            ]
            shape = (first_audio.shape, first_video.shape)

            indices = [next_window]
            audio_chunks = [first_audio]
            video_chunks = [first_video]
            following_window = next_window + 1
            while following_window < window_count and len(indices) < batch_size:
                audio_start = following_window * duration * 100
                video_start = following_window * duration * 25
                audio_chunk = audio_features[
                    audio_start : (following_window + 1) * duration * 100, :
                ]
                video_chunk = video_features[
                    video_start : (following_window + 1) * duration * 25, :, :
                ]
                if (audio_chunk.shape, video_chunk.shape) != shape:
                    break
                indices.append(following_window)
                audio_chunks.append(audio_chunk)
                video_chunks.append(video_chunk)
                following_window += 1

            batch_scores = _score_batch(model, audio_chunks, video_chunks)
            for batch_index, window_index in enumerate(indices):
                windows[window_index] = batch_scores[batch_index]
            next_window = following_window

        if any(window is None for window in windows):
            raise RuntimeError(
                "TalkNet scoring did not return every window for duration {}."
                .format(duration)
            )
        scores_by_duration[duration] = np.concatenate(windows)

    combined = np.stack(
        [scores_by_duration[duration] for duration in DURATION_SET],
        axis=0,
    )
    return np.round(np.mean(combined, axis=0), 1).astype(float)


def _compare_scores(reference, candidate) -> dict[str, float | int]:
    import numpy as np

    reference = np.asarray(reference, dtype=float).reshape(-1)
    candidate = np.asarray(candidate, dtype=float).reshape(-1)
    if reference.shape != candidate.shape:
        raise ValueError(
            "Score lengths differ: baseline {}, candidate {}."
            .format(reference.size, candidate.size)
        )
    difference = np.abs(reference - candidate)
    return {
        "score_count": int(reference.size),
        "exact_score_count": int(np.count_nonzero(difference == 0)),
        "max_absolute_score_difference": float(difference.max(initial=0.0)),
        "mean_absolute_score_difference": float(difference.mean()),
        "active_inactive_agreement_percent": float(
            100.0 * np.mean((reference >= 0) == (candidate >= 0))
        ),
    }


def _synchronize(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_model(device, logger: _ExperimentLog):
    import torch

    if str(TALKNET_REPO) not in sys.path:
        sys.path.insert(0, str(TALKNET_REPO))
    checkpoint = TALKNET_REPO / "pretrain_TalkSet.model"
    if not checkpoint.is_file():
        raise FileNotFoundError("TalkNet checkpoint not found: {}".format(checkpoint))

    original_cwd = Path.cwd()
    try:
        os.chdir(TALKNET_REPO)
        from talkNet import talkNet

        model = talkNet(device=device)
        model.loadParameters(str(checkpoint))
        model.eval()
    finally:
        os.chdir(original_cwd)

    if device.type == "cuda":
        logger.write("GPU: {}".format(torch.cuda.get_device_name(device)))
    logger.write("TalkNet scoring model loaded; face detector was not loaded.")
    return model


def _warm_up(model) -> None:
    import numpy as np

    audio = np.zeros((100, 13), dtype=np.float32)
    video = np.zeros((25, 112, 112), dtype=np.float32)
    _score_batch(model, [audio], [video])
    _synchronize(model.device)


def run_benchmark(
    run_log: Path,
    max_tracks: int,
    batch_size: int,
    device_mode: str,
    logger: _ExperimentLog,
) -> dict[str, Any]:
    import torch

    run_log = run_log.expanduser().resolve()
    if not run_log.is_file():
        raise FileNotFoundError("Pipeline run log not found: {}".format(run_log))
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for this experiment.")
    if max_tracks < 0:
        raise ValueError("max_tracks must be zero (all tracks) or greater.")

    logged_timings = _read_logged_timings(run_log)
    if not logged_timings:
        raise ValueError("No pipeline timing records were found in {}".format(run_log))
    logger.write("Source pipeline log: {}".format(run_log))
    for stage, seconds in logged_timings.items():
        logger.write("Logged baseline {}: {:.3f}s".format(stage, seconds))

    talknet_run_dir, crop_dir, baseline_path, track_files = _locate_artifacts(
        run_log
    )
    saved_scores = _load_baseline_scores(baseline_path)
    if len(saved_scores) != len(track_files):
        raise ValueError(
            "The saved baseline has {} tracks, but the crop directory has {}."
            .format(len(saved_scores), len(track_files))
        )

    selected_count = len(track_files) if max_tracks == 0 else min(
        max_tracks,
        len(track_files),
    )
    track_files = track_files[:selected_count]
    saved_scores = saved_scores[:selected_count]
    logger.write(
        "Using {} of {} saved face-track clips from {}.".format(
            selected_count,
            len(list(crop_dir.glob("*.avi"))),
            crop_dir,
        )
    )
    logger.write("Saved baseline score file: {}".format(baseline_path))

    device = torch.device(
        "cuda" if device_mode == "auto" and torch.cuda.is_available()
        else "cpu" if device_mode == "auto"
        else device_mode
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    model = _load_model(device, logger)
    _warm_up(model)
    logger.write("Model warm-up completed; warm-up time is excluded.")

    track_results = []
    baseline_total = 0.0
    candidate_total = 0.0
    feature_load_total = 0.0

    for track_index, (video_path, saved_score) in enumerate(
        zip(track_files, saved_scores)
    ):
        audio_path = crop_dir / (video_path.stem + ".wav")
        feature_started = time.perf_counter()
        audio_features, video_features, length = _load_track_features(
            audio_path,
            video_path,
        )
        feature_elapsed = time.perf_counter() - feature_started
        feature_load_total += feature_elapsed

        if track_index % 2 == 0:
            run_order = (("batch_1", 1), ("candidate", batch_size))
        else:
            run_order = (("candidate", batch_size), ("batch_1", 1))

        track_scores = {}
        track_times = {}
        for label, window_batch_size in run_order:
            _synchronize(device)
            started = time.perf_counter()
            track_scores[label] = _score_track(
                model,
                audio_features,
                video_features,
                length,
                window_batch_size,
            )
            _synchronize(device)
            elapsed = time.perf_counter() - started
            track_times[label] = elapsed

        baseline_total += track_times["batch_1"]
        candidate_total += track_times["candidate"]
        baseline_replay_comparison = _compare_scores(
            saved_score,
            track_scores["batch_1"],
        )
        candidate_comparison = _compare_scores(
            track_scores["batch_1"],
            track_scores["candidate"],
        )
        track_result = {
            "track_index": track_index,
            "track_id": video_path.stem,
            "duration_seconds": round(length, 3),
            "frame_score_count": int(track_scores["candidate"].size),
            "feature_load_seconds": round(feature_elapsed, 3),
            "batch_1_scoring_seconds": round(track_times["batch_1"], 3),
            "candidate_scoring_seconds": round(track_times["candidate"], 3),
            "candidate_speedup": round(
                track_times["batch_1"] / track_times["candidate"],
                3,
            ) if track_times["candidate"] > 0 else None,
            "batch_1_vs_saved_scores": baseline_replay_comparison,
            "candidate_vs_batch_1_scores": candidate_comparison,
        }
        track_results.append(track_result)
        logger.write(
            "Track {}/{} {}: load {:.2f}s, batch-1 {:.2f}s, batch-{} {:.2f}s, "
            "speedup {:.2f}x, score sign agreement {:.2f}%.".format(
                track_index + 1,
                selected_count,
                video_path.stem,
                feature_elapsed,
                track_times["batch_1"],
                batch_size,
                track_times["candidate"],
                track_times["batch_1"] / track_times["candidate"]
                if track_times["candidate"] > 0
                else 0.0,
                candidate_comparison["active_inactive_agreement_percent"],
            )
        )

    return {
        "status": "completed",
        "source_run_log": str(run_log),
        "talknet_run_directory": str(talknet_run_dir),
        "crop_directory": str(crop_dir),
        "saved_baseline_scores": str(baseline_path),
        "logged_pipeline_timings_seconds": logged_timings,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
        "batch_size": batch_size,
        "tracks_available": len(list(crop_dir.glob("*.avi"))),
        "tracks_tested": selected_count,
        "feature_load_seconds_total": round(feature_load_total, 3),
        "batch_1_scoring_seconds_total": round(baseline_total, 3),
        "candidate_scoring_seconds_total": round(candidate_total, 3),
        "overall_scoring_speedup": round(
            baseline_total / candidate_total,
            3,
        ) if candidate_total > 0 else None,
        "tracks": track_results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare TalkNet's sequential scoring with experimental batched "
            "scoring using saved crops and scores from a completed pipeline run."
        )
    )
    parser.add_argument(
        "--run-log",
        required=True,
        type=Path,
        help="run.log from the completed webcamONOFF pipeline run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Number of same-length windows scored together (default: 2).",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=10,
        help="Tracks to benchmark; use 0 to test every saved track (default: 10).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    args = parser.parse_args(argv)

    output_dir = OUTPUT_ROOT / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = _ExperimentLog(output_dir / "benchmark.log")
    try:
        logger.write("Isolated TalkNet batching experiment started.")
        logger.write("No production source files or source-run artifacts are modified.")
        result = run_benchmark(
            args.run_log,
            args.max_tracks,
            args.batch_size,
            args.device,
            logger,
        )
        result["completed_at"] = datetime.now().astimezone().isoformat()
        result["experiment_log"] = str(output_dir / "benchmark.log")
        summary_path = output_dir / "benchmark_summary.json"
        summary_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.write("Benchmark summary: {}".format(summary_path))
        logger.write("Experiment completed.")
        return 0
    except Exception as error:
        logger.write(
            "Experiment failed: {}: {}".format(type(error).__name__, error)
        )
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
