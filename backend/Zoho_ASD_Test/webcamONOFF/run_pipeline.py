import argparse
import importlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
_VENV_BIN = "Scripts" if os.name == "nt" else "bin"
_PYTHON = "python.exe" if os.name == "nt" else "python"
PIPELINE_PYTHON = Path(
    os.environ.get(
        "ZOHOMEETINGIQ_TALKNET_PYTHON",
        str(PROJECT_ROOT / ".venv-talknet" / _VENV_BIN / _PYTHON),
    )
).expanduser().resolve()
WEBCAMOFF_DIR = PROJECT_ROOT / "webcamoff"
WEBCAMOFF_SCRIPT = WEBCAMOFF_DIR / "run_webcamoff_optimized.py"
_WEBCAMOFF_DEFAULT_PYTHON = (
    WEBCAMOFF_DIR / ".venv" / _VENV_BIN / _PYTHON
)
WEBCAMOFF_PYTHON = Path(
    os.environ.get(
        "ZOHOMEETINGIQ_WEBCAMOFF_PYTHON",
        str(
            _WEBCAMOFF_DEFAULT_PYTHON
            if _WEBCAMOFF_DEFAULT_PYTHON.is_file()
            else PIPELINE_PYTHON
        ),
    )
).expanduser().resolve()
OUTPUT_ROOT = Path(
    os.environ.get(
        "ZOHOMEETINGIQ_HYBRID_OUTPUT_ROOT",
        str(SCRIPT_DIR / "output"),
    )
).expanduser().resolve()

if __package__:
    from .merge_evidence import (
        finalize_from_evidence,
        finalize_names,
        unresolved_turn_indices,
    )
    from .video_utils import video_duration_seconds as _video_duration_seconds
else:
    from merge_evidence import (
        finalize_from_evidence,
        finalize_names,
        unresolved_turn_indices,
    )
    from video_utils import video_duration_seconds as _video_duration_seconds


class _RunLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout

    def _write(self, stream, message: str) -> None:
        stream.write(message)
        stream.flush()
        self._file.write(message)
        self._file.flush()

    def log(self, message: str) -> None:
        line = "{} {}".format(datetime.now().astimezone().isoformat(), message)
        self._write(self._stdout, line + "\n")

    def child_output(self, stage: str, message: str) -> None:
        line = message.rstrip("\r\n")
        if line:
            self.log("[{}] {}".format(stage, line))

    def run_command(self, command: list[str], cwd: Path, stage: str) -> None:
        self.log("[{}] subprocess started: {}".format(stage, command[1:3]))
        started = time.perf_counter()
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            if process.stdout is None:
                raise RuntimeError("Subprocess output stream was not created.")
            with process.stdout:
                for line in process.stdout:
                    self.child_output(stage, line)
            return_code = process.wait()
        except Exception:
            self.log(
                "[{}] subprocess launch/read failed after {:.2f}s\n{}".format(
                    stage,
                    time.perf_counter() - started,
                    traceback.format_exc(),
                )
            )
            raise
        elapsed = time.perf_counter() - started
        if return_code:
            self.log(
                "[{}] subprocess failed with exit code {} after {:.2f}s".format(
                    stage,
                    return_code,
                    elapsed,
                )
            )
            raise subprocess.CalledProcessError(return_code, command)
        self.log("[{}] subprocess completed in {:.2f}s".format(stage, elapsed))

    def close(self) -> None:
        self._file.close()


class _Tee(io.TextIOBase):
    def __init__(self, stream, run_log: _RunLog):
        self._stream = stream
        self._run_log = run_log

    def write(self, text: str) -> int:
        if text:
            self._stream.write(text)
            self._stream.flush()
            self._run_log._file.write(text)
            self._run_log._file.flush()
        return len(text)

    def flush(self) -> None:
        self._stream.flush()
        self._run_log._file.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    @property
    def encoding(self) -> str:
        return self._stream.encoding or "utf-8"


def _timed_stage(
    run_log: _RunLog,
    stages: dict[str, dict[str, Any]],
    name: str,
    operation: Callable[[], Any],
):
    run_log.log("[{}] started".format(name))
    started = time.perf_counter()
    try:
        result = operation()
    except Exception as error:
        elapsed = round(time.perf_counter() - started, 3)
        stages[name] = {
            "status": "failed",
            "duration_seconds": elapsed,
            "error": "{}: {}".format(type(error).__name__, error),
        }
        run_log.log(
            "[{}] failed after {:.2f}s: {}\n{}".format(
                name,
                elapsed,
                error,
                traceback.format_exc(),
            )
        )
        raise
    elapsed = round(time.perf_counter() - started, 3)
    stages[name] = {"status": "completed", "duration_seconds": elapsed}
    run_log.log("[{}] completed in {:.2f}s".format(name, elapsed))
    return result


def _load_transcript_diarization(
    transcript_path: Path,
    video_path: Path,
    duration_seconds: float,
    source_start_seconds: float = 0.0,
) -> dict:
    transcript = json.loads(
        transcript_path.read_text(encoding="utf-8-sig")
    )
    if isinstance(transcript, list):
        source_turns = transcript
        recording_id = None
    elif isinstance(transcript, dict):
        source_turns = transcript.get("conversation")
        if source_turns is None:
            source_turns = transcript.get("turns")
        recording_id = transcript.get("recording_id")
    else:
        raise ValueError(
            "Transcript JSON must be a segment list or an object containing "
            "a conversation/turns list."
        )
    if not isinstance(source_turns, list) or not source_turns:
        raise ValueError("Transcript JSON must contain at least one turn.")

    turns = []
    previous_start = -1.0
    for index, source in enumerate(source_turns, start=1):
        if not isinstance(source, dict):
            raise ValueError("Transcript turn {} must be an object.".format(index))
        try:
            start = float(source["start"])
            end = float(source["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Transcript turn {} must have numeric start and end values.".format(
                    index
                )
            ) from error
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(
                "Transcript turn {} has an invalid time range.".format(index)
            )
        if start < previous_start:
            raise ValueError("Transcript turns must be in chronological order.")
        previous_start = start
        window_end = source_start_seconds + duration_seconds
        if start >= window_end or end <= source_start_seconds:
            continue

        clipped_start = max(start, source_start_seconds) - source_start_seconds
        clipped_end = min(end, window_end) - source_start_seconds
        if clipped_end <= clipped_start:
            continue
        speaker_id = source.get("speaker_id")
        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ValueError(
                "Transcript turn {} must have a non-empty speaker_id.".format(
                    index
                )
            )
        speaker_id = speaker_id.strip()
        text = source.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Transcript turn {} text must be a string.".format(index))

        source_words = source.get("words")
        words = []
        if isinstance(source_words, list):
            for source_word in source_words:
                if not isinstance(source_word, dict):
                    raise ValueError(
                        "Transcript turn {} contains an invalid word.".format(index)
                    )
                try:
                    word_start = float(source_word["start"])
                    word_end = float(source_word["end"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        "Transcript turn {} contains a word without numeric times."
                        .format(index)
                    ) from error
                if (
                    not math.isfinite(word_start)
                    or not math.isfinite(word_end)
                    or word_start < 0
                    or word_end <= word_start
                ):
                    raise ValueError(
                        "Transcript turn {} contains an invalid word time range."
                        .format(index)
                    )
                word_start = max(
                    clipped_start + source_start_seconds,
                    word_start,
                )
                word_end = min(
                    clipped_end + source_start_seconds,
                    word_end,
                )
                if word_end > word_start:
                    words.append({
                        "text": str(source_word.get("text") or ""),
                        "start": word_start - source_start_seconds,
                        "end": word_end - source_start_seconds,
                        "speaker_id": speaker_id,
                    })

        if not words:
            words = [{
                "text": text,
                "start": clipped_start,
                "end": clipped_end,
                "speaker_id": speaker_id,
            }]
        turns.append({
            "turn_id": str(source.get("turn_id") or "TURN_{:04d}".format(index)),
            "speaker_id": speaker_id,
            "start": clipped_start,
            "end": clipped_end,
            "text": text,
            "words": words,
            "overlap": bool(source.get("overlap", False)),
        })

    if not turns:
        raise ValueError(
            "Transcript contains no speaker turns in the requested video duration."
        )
    return {
        "recording_id": recording_id,
        "source_video": str(video_path),
        "duration_seconds": duration_seconds,
        "source_interval": {
            "start_seconds": 0.0,
            "end_seconds": duration_seconds,
        },
        "turns": turns,
    }


def _prepare_video(
    video_path: Path,
    output_dir: Path,
    start_seconds: float,
    duration_seconds: float | None,
) -> tuple[Path, float | None]:
    source_duration = _video_duration_seconds(video_path)
    if start_seconds >= source_duration:
        raise ValueError(
            "--start-seconds must be earlier than the video duration."
        )
    available_duration = source_duration - start_seconds
    selected_duration = (
        min(duration_seconds, available_duration)
        if duration_seconds is not None
        else available_duration
    )
    if selected_duration <= 0:
        raise ValueError("The requested video interval is empty.")
    if (
        start_seconds == 0
        and selected_duration >= source_duration - 0.001
    ):
        return video_path, (
            selected_duration if duration_seconds is not None else None
        )

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to extract the requested clip.")
    clips_dir = OUTPUT_ROOT / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_path = clips_dir / "{}_window.mp4".format(output_dir.name)
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(start_seconds),
            "-i",
            str(video_path),
            "-t",
            str(selected_duration),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "fps=25",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(clip_path),
        ],
        check=True,
    )
    if not clip_path.is_file():
        raise RuntimeError("ffmpeg completed without creating the requested clip.")
    clip_duration = _video_duration_seconds(clip_path)
    return clip_path, min(selected_duration, clip_duration)


def _create_audio_diarization(
    video_path: Path,
    output_dir: Path,
    duration_seconds: float,
    diarization_json_path: Path | None,
    source_start_seconds: float,
) -> tuple[dict, Path]:
    diarization_path = output_dir / "diarization.json"
    if diarization_json_path is not None:
        diarization = _load_transcript_diarization(
            diarization_json_path,
            video_path,
            duration_seconds,
            source_start_seconds,
        )
        diarization_path.write_text(
            json.dumps(diarization, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return diarization, diarization_path

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to extract audio for diarization.")
    project_root = str(PROJECT_ROOT)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    analysis = importlib.import_module("diarization.run_60s_analysis")

    with tempfile.TemporaryDirectory(
        prefix="audio_",
        dir=output_dir,
    ) as temporary_dir:
        audio_path = Path(temporary_dir) / "clip.wav"
        analysis.extract_audio(
            ffmpeg,
            video_path,
            audio_path,
            duration_seconds,
        )
        diarization = analysis.make_diarization(
            audio_path,
            video_path,
            diarization_path,
            duration_seconds,
        )
    return diarization, diarization_path


def _project_webcamoff_segments(
    diarization: dict,
    turn_indices: list[int] | None = None,
) -> list[dict]:
    turns = diarization.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("Audio diarization must contain at least one turn.")
    selected_indices = (
        list(range(len(turns))) if turn_indices is None else list(turn_indices)
    )
    if (
        any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= len(turns)
            for index in selected_indices
        )
        or len(set(selected_indices)) != len(selected_indices)
    ):
        raise ValueError("Webcam-off turn indices must be unique valid indices.")
    segments = []
    for turn_index in selected_indices:
        turn = turns[turn_index]
        if not isinstance(turn, dict):
            raise ValueError(
                "Diarization turn {} must be an object.".format(turn_index + 1)
            )
        try:
            start = float(turn["start"])
            end = float(turn["end"])
            speaker_id = str(turn["speaker_id"]).strip()
            text = turn["text"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Diarization turn {} is missing required data.".format(
                    turn_index + 1
                )
            ) from error
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
            or not speaker_id
            or not isinstance(text, str)
        ):
            raise ValueError(
                "Diarization turn {} has invalid data.".format(turn_index + 1)
            )
        segments.append({
            "start": start,
            "end": end,
            "speaker_id": speaker_id,
            "text": text,
        })
    return segments


def _write_unresolved_named_segments(
    diarization: dict,
    output_dir: Path,
) -> Path:
    segments = _project_webcamoff_segments(diarization)
    named_segments = [
        {
            "start": segment["start"],
            "end": segment["end"],
            "speaker_name": ["Unknown"],
            "text": segment["text"],
        }
        for segment in segments
    ]
    output_path = output_dir / "diarization_named.json"
    output_path.write_text(
        json.dumps(named_segments, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def _run_webcamoff(
    video_path: Path,
    diarization: dict,
    output_dir: Path,
    run_log: _RunLog | None = None,
    target_turn_indices: list[int] | None = None,
) -> Path:
    if not WEBCAMOFF_PYTHON.is_file():
        raise FileNotFoundError(
            "Webcam-off Python environment not found: {}".format(
                WEBCAMOFF_PYTHON
            )
        )
    if not WEBCAMOFF_SCRIPT.is_file():
        raise FileNotFoundError(
            "Webcam-off runner not found: {}".format(WEBCAMOFF_SCRIPT)
        )
    projected_segments = _project_webcamoff_segments(
        diarization,
        target_turn_indices,
    )
    if not projected_segments:
        raise ValueError("Webcam-off fallback requires at least one turn.")
    diarization_path = output_dir / "webcamoff_diarization.json"
    diarization_path.write_text(
        json.dumps(
            projected_segments,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    start_seconds = min(float(segment["start"]) for segment in projected_segments)
    webcamoff_output_dir = output_dir / "webcamoff_evidence"
    command = [
        str(WEBCAMOFF_PYTHON),
        str(WEBCAMOFF_SCRIPT),
        "--video",
        str(video_path),
        "--diarization",
        str(diarization_path),
        "--start",
        str(start_seconds),
        "--output-dir",
        str(webcamoff_output_dir),
    ]
    if run_log is None:
        subprocess.run(command, cwd=WEBCAMOFF_DIR, check=True)
    else:
        run_log.run_command(command, WEBCAMOFF_DIR, "webcamoff")
    output_path = webcamoff_output_dir / "segments_with_speaker_names.json"
    if not output_path.is_file():
        raise RuntimeError(
            "Webcam-off runner completed without producing {}".format(
                output_path
            )
        )
    return output_path


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    duration_seconds: float | None = None,
    start_seconds: float = 0.0,
    diarization_json_path: Path | None = None,
) -> dict:
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError("Video file does not exist: {}".format(video_path))
    if duration_seconds is not None and (
        not math.isfinite(duration_seconds) or duration_seconds <= 0
    ):
        raise ValueError("duration_seconds must be finite and greater than zero.")
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("start_seconds must be finite and non-negative.")
    if start_seconds > 0 and duration_seconds is None:
        raise ValueError("start_seconds requires duration_seconds.")
    if not PIPELINE_PYTHON.is_file():
        raise FileNotFoundError(
            "TalkNet Python environment not found: {}".format(PIPELINE_PYTHON)
        )
    if diarization_json_path is not None:
        diarization_json_path = diarization_json_path.expanduser().resolve()
        if not diarization_json_path.is_file():
            raise FileNotFoundError(
                "Diarization JSON not found: {}".format(diarization_json_path)
            )

    output_root = OUTPUT_ROOT.resolve()
    output_dir = output_dir.expanduser()
    output_dir = (
        output_dir if output_dir.is_absolute() else output_root / output_dir
    ).resolve()
    try:
        output_dir.relative_to(output_root)
    except ValueError as error:
        raise ValueError(
            "--output-dir must be inside {}".format(output_root)
        ) from error
    if output_dir == output_root:
        raise ValueError("output_dir must name a run directory under output.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty; choose a new directory: {}".format(
                output_dir
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    summary_path = output_dir / "run_summary.json"
    run_log = _RunLog(log_path)
    started_at = datetime.now(timezone.utc).isoformat()
    stages: dict[str, dict[str, Any]] = {}
    summary = {
        "status": "running",
        "video_path": str(video_path),
        "output_dir": str(output_dir),
        "diarization_json_path": (
            str(diarization_json_path) if diarization_json_path else None
        ),
        "started_at_utc": started_at,
        "log_path": str(log_path),
        "stages": stages,
    }
    run_log.log("Hybrid pipeline started.")
    run_log.log("Video: {}".format(video_path))
    run_log.log("Output directory: {}".format(output_dir))
    run_log.log(
        "Diarization input: {}".format(
            diarization_json_path or "generate from video audio"
        )
    )
    overall_started = time.perf_counter()

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    try:
        with (
            redirect_stdout(_Tee(original_stdout, run_log)),
            redirect_stderr(_Tee(original_stderr, run_log)),
        ):
            def prepare_video() -> tuple[Path, float]:
                processing_video, processing_duration = _prepare_video(
                    video_path,
                    output_dir,
                    start_seconds,
                    duration_seconds,
                )
                if processing_duration is None:
                    processing_duration = _video_duration_seconds(processing_video)
                return processing_video, processing_duration

            processing_video, processing_duration = _timed_stage(
                run_log,
                stages,
                "prepare_video",
                prepare_video,
            )
            summary.update({
                "processing_video_path": str(processing_video),
                "duration_seconds": processing_duration,
            })

            diarization, diarization_path = _timed_stage(
                run_log,
                stages,
                "audio_diarization",
                lambda: _create_audio_diarization(
                    processing_video,
                    output_dir,
                    processing_duration,
                    diarization_json_path,
                    start_seconds,
                ),
            )
            summary["diarization_path"] = str(diarization_path)

            try:
                final_path = _timed_stage(
                    run_log,
                    stages,
                    "talknet_identity_and_merge",
                    lambda: finalize_names(
                        processing_video,
                        output_dir,
                        processing_duration,
                        output_callback=lambda line: run_log.child_output(
                            "talknet_identity",
                            line,
                        ),
                    ),
                )
            except subprocess.CalledProcessError as error:
                if (error.returncode & 0xFFFFFFFF) != 0xC0000005:
                    raise
                warning = (
                    "TalkNet identity process crashed with Windows access "
                    "violation (0xC0000005); keeping WhisperX diarization "
                    "with unresolved speaker names so transcript indexing "
                    "can continue."
                )
                stages["talknet_identity_and_merge"].update({
                    "status": "degraded",
                    "error": warning,
                })
                summary.setdefault("warnings", []).append(warning)
                run_log.log("[WARNING] " + warning)
                final_path = _write_unresolved_named_segments(
                    diarization,
                    output_dir,
                )
                summary["unresolved_turn_indices_after_talknet"] = list(
                    range(len(diarization["turns"]))
                )
                stages["webcamoff_evidence"] = {
                    "status": "skipped",
                    "reason": (
                        "TalkNet identity evidence is unavailable after its "
                        "native process crash."
                    ),
                }
            else:
                initial_named_segments = json.loads(
                    final_path.read_text(encoding="utf-8-sig")
                )
                fallback_turn_indices = unresolved_turn_indices(
                    diarization,
                    initial_named_segments,
                )
                summary["unresolved_turn_indices_after_talknet"] = (
                    fallback_turn_indices
                )
                if fallback_turn_indices:
                    run_log.log(
                        "TalkNet left {} unresolved turn(s); webcam-off fallback "
                        "will inspect only those speech intervals.".format(
                            len(fallback_turn_indices)
                        )
                    )
                    try:
                        webcamoff_path = _timed_stage(
                            run_log,
                            stages,
                            "webcamoff_evidence",
                            lambda: _run_webcamoff(
                                processing_video,
                                diarization,
                                output_dir,
                                run_log,
                                fallback_turn_indices,
                            ),
                        )
                    except subprocess.CalledProcessError as error:
                        if (error.returncode & 0xFFFFFFFF) != 0xC0000005:
                            raise
                        warning = (
                            "Webcam-off evidence process crashed with Windows "
                            "access violation (0xC0000005); continuing with "
                            "TalkNet evidence. Some speaker names may remain "
                            "unresolved."
                        )
                        stages["webcamoff_evidence"].update({
                            "status": "degraded",
                            "error": warning,
                        })
                        summary.setdefault("warnings", []).append(warning)
                        run_log.log("[WARNING] " + warning)
                        final_path = _timed_stage(
                            run_log,
                            stages,
                            "final_identity_merge",
                            lambda: finalize_from_evidence(output_dir),
                        )
                    else:
                        summary["webcamoff_evidence_path"] = str(webcamoff_path)
                        webcamoff_segments = json.loads(
                            webcamoff_path.read_text(encoding="utf-8-sig")
                        )
                        diagnostics_path = (
                            webcamoff_path.parent
                            / "speaker_identification_diagnostics.json"
                        )
                        if not diagnostics_path.is_file():
                            raise FileNotFoundError(
                                "Webcam-off diagnostics not found: {}".format(
                                    diagnostics_path
                                )
                            )
                        reliability_diagnostics = json.loads(
                            diagnostics_path.read_text(encoding="utf-8-sig")
                        )
                        final_path = _timed_stage(
                            run_log,
                            stages,
                            "final_identity_merge",
                            lambda: finalize_from_evidence(
                                output_dir,
                                webcamoff_segments=webcamoff_segments,
                                webcamoff_turn_indices=fallback_turn_indices,
                                reliability_diagnostics=reliability_diagnostics,
                            ),
                        )
                else:
                    stages["webcamoff_evidence"] = {
                        "status": "skipped",
                        "reason": "TalkNet resolved every diarization turn.",
                    }
                    run_log.log(
                        "TalkNet resolved every turn; webcam-off fallback skipped."
                    )
            final_named_segments = json.loads(
                final_path.read_text(encoding="utf-8-sig")
            )
            summary["unresolved_turn_count"] = len(
                unresolved_turn_indices(diarization, final_named_segments)
            )
            summary.update({
                "status": "completed",
                "final_json_path": str(final_path),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            summary["total_duration_seconds"] = round(
                time.perf_counter() - overall_started,
                3,
            )
            summary["stages"] = stages
            summary["summary_path"] = str(summary_path)
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            run_log.log("Run completed in {:.2f}s.".format(
                summary["total_duration_seconds"]
            ))
            run_log.log("Final JSON: {}".format(final_path))
            run_log.log("Run summary: {}".format(summary_path))
            return summary
    except Exception as error:
        summary.update({
            "status": "failed",
            "error": "{}: {}".format(type(error).__name__, error),
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_duration_seconds": round(
                time.perf_counter() - overall_started,
                3,
            ),
            "summary_path": str(summary_path),
        })
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        run_log.log("Pipeline failed: {}".format(summary["error"]))
        run_log.log("Run summary: {}".format(summary_path))
        raise
    finally:
        run_log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run the hybrid camera-on/camera-off speaker pipeline for one "
            "video and write its final JSON under webcamONOFF/output."
        )
    )
    parser.add_argument(
        "--video",
        required=True,
        type=Path,
        help="Path to any meeting video.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Optional run directory under webcamONOFF/output. By default, "
            "a unique directory is created for this run."
        ),
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        help="Optionally process only the first N seconds.",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Optionally start at this source-video time; use with --duration-seconds.",
    )
    parser.add_argument(
        "--diarization-json",
        "--transcript-json",
        dest="diarization_json",
        type=Path,
        help=(
            "Use an existing diarization JSON with timed segments and "
            "speaker IDs instead of generating diarization."
        ),
    )
    args = parser.parse_args(argv)

    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error("Video file does not exist: {}".format(video_path))
    if args.duration_seconds is not None and (
        not math.isfinite(args.duration_seconds)
        or args.duration_seconds <= 0
    ):
        parser.error("--duration-seconds must be a finite number greater than zero.")
    if not math.isfinite(args.start_seconds) or args.start_seconds < 0:
        parser.error("--start-seconds must be a finite number greater than or equal to zero.")
    if args.start_seconds > 0 and args.duration_seconds is None:
        parser.error("--start-seconds requires --duration-seconds.")
    if not PIPELINE_PYTHON.is_file():
        parser.error(
            "TalkNet Python environment not found: {}".format(PIPELINE_PYTHON)
        )
    diarization_json_path = None
    if args.diarization_json is not None:
        diarization_json_path = args.diarization_json.expanduser().resolve()
        if not diarization_json_path.is_file():
            parser.error(
                "Diarization JSON not found: {}".format(diarization_json_path)
            )

    output_root = OUTPUT_ROOT.resolve()
    if args.output_dir is None:
        run_name = "{}_{}".format(
            video_path.stem,
            datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        )
        output_dir = output_root / run_name
    else:
        requested_output = args.output_dir.expanduser()
        output_dir = (
            requested_output
            if requested_output.is_absolute()
            else output_root / requested_output
        ).resolve()

    try:
        output_dir.relative_to(output_root)
    except ValueError:
        parser.error("--output-dir must be inside {}".format(output_root))
    if output_dir == output_root:
        parser.error("--output-dir must name a run directory under the output folder.")
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            "Output directory is not empty; choose a new directory: {}".format(
                output_dir
            )
        )

    result = run_pipeline(
        video_path,
        output_dir,
        duration_seconds=args.duration_seconds,
        start_seconds=args.start_seconds,
        diarization_json_path=diarization_json_path,
    )
    print("Final JSON: {}".format(result["final_json_path"]))


if __name__ == "__main__":
    main()
