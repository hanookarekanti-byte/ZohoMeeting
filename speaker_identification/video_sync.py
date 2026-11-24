from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Iterator

import av

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamTiming:
    codec_type: str
    start_seconds: float | None
    duration_seconds: float | None
    time_base: str | None
    width: int | None = None
    height: int | None = None
    frame_rate: float | None = None


@dataclass(frozen=True)
class MediaTiming:
    recording_path: str
    source: str
    audio: StreamTiming | None
    video: StreamTiming | None
    audio_video_offset_seconds: float | None
    duration_delta_seconds: float | None
    synchronization_reliable: bool
    synchronization_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def audio_to_video_time(self, audio_seconds: float) -> float | None:
        if self.audio_video_offset_seconds is None:
            return None
        return float(audio_seconds) - self.audio_video_offset_seconds


def _number(value: Any) -> float | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fraction(value: Any) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        return float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return None


def _find_ffprobe() -> Path | None:
    found = shutil.which("ffprobe")
    if found:
        return Path(found)
    if os.name == "nt":
        try:
            from project_config import get_ffmpeg_bin

            directory = get_ffmpeg_bin()
            if directory:
                candidate = directory / "ffprobe.exe"
                if candidate.is_file():
                    return candidate
        except (ImportError, OSError):
            LOGGER.debug("Project FFmpeg discovery was unavailable.", exc_info=True)
    return None


def _timing_from_ffprobe(stream: dict[str, Any]) -> StreamTiming:
    return StreamTiming(
        codec_type=str(stream.get("codec_type", "")),
        start_seconds=_number(stream.get("start_time")),
        duration_seconds=_number(stream.get("duration")),
        time_base=str(stream.get("time_base")) if stream.get("time_base") else None,
        width=int(stream["width"]) if stream.get("width") else None,
        height=int(stream["height"]) if stream.get("height") else None,
        frame_rate=_fraction(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
    )


def _timing_from_pyav(stream: Any) -> StreamTiming:
    time_base = stream.time_base
    start = (
        float(stream.start_time * time_base)
        if stream.start_time is not None and time_base is not None
        else None
    )
    duration = (
        float(stream.duration * time_base)
        if stream.duration is not None and time_base is not None
        else None
    )
    average_rate = getattr(stream, "average_rate", None)
    return StreamTiming(
        codec_type=str(stream.type),
        start_seconds=start,
        duration_seconds=duration,
        time_base=str(time_base) if time_base is not None else None,
        width=int(stream.width) if stream.type == "video" else None,
        height=int(stream.height) if stream.type == "video" else None,
        frame_rate=float(average_rate) if average_rate else None,
    )


def _combine_timing(
    path: Path,
    source: str,
    audio: StreamTiming | None,
    video: StreamTiming | None,
    offset_tolerance_seconds: float,
) -> MediaTiming:
    offset = None
    if audio and video and audio.start_seconds is not None and video.start_seconds is not None:
        offset = video.start_seconds - audio.start_seconds

    delta = None
    if audio and video and audio.duration_seconds is not None and video.duration_seconds is not None:
        delta = video.duration_seconds - audio.duration_seconds

    reasons = []
    if audio is None:
        reasons.append("Audio stream is missing.")
    if video is None:
        reasons.append("Video stream is missing.")
    if offset is None:
        reasons.append("Audio/video stream start timestamps are unavailable.")
    if delta is None:
        reasons.append("Audio/video stream durations are unavailable.")
    elif abs(delta) > offset_tolerance_seconds:
        reasons.append(
            f"Audio/video stream durations differ by {delta:.3f} seconds."
        )

    return MediaTiming(
        recording_path=str(path),
        source=source,
        audio=audio,
        video=video,
        audio_video_offset_seconds=offset,
        duration_delta_seconds=delta,
        synchronization_reliable=not reasons,
        synchronization_reason=" ".join(reasons) or None,
    )


def probe_media(
    path: Path,
    offset_tolerance_seconds: float = 0.25,
) -> MediaTiming:
    if not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")

    ffprobe = _find_ffprobe()
    if ffprobe:
        command = [
            str(ffprobe),
            "-v", "error",
            "-show_entries",
            "stream=codec_type,start_time,duration,time_base,width,height,avg_frame_rate,r_frame_rate",
            "-of", "json",
            str(path),
        ]
        try:
            output = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            streams = json.loads(output.stdout).get("streams", [])
            audio_raw = next(
                (item for item in streams if item.get("codec_type") == "audio"),
                None,
            )
            video_raw = next(
                (item for item in streams if item.get("codec_type") == "video"),
                None,
            )
            return _combine_timing(
                path,
                "ffprobe",
                _timing_from_ffprobe(audio_raw) if audio_raw else None,
                _timing_from_ffprobe(video_raw) if video_raw else None,
                offset_tolerance_seconds,
            )
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
            LOGGER.warning("FFprobe failed for %s; probing with PyAV: %s", path, exc)

    with av.open(str(path)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        return _combine_timing(
            path,
            "pyav",
            _timing_from_pyav(audio_stream) if audio_stream else None,
            _timing_from_pyav(video_stream) if video_stream else None,
            offset_tolerance_seconds,
        )


def iter_extract_frames(
    path: Path,
    presentation_seconds: Iterable[float],
) -> Iterator[dict[str, Any]]:
    targets = sorted({max(0.0, float(value)) for value in presentation_seconds})
    if not targets:
        return

    import numpy as np

    with av.open(str(path)) as container:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            raise ValueError(f"No video stream is available in {path}.")

        stream_start = (
            float(video_stream.start_time * video_stream.time_base)
            if video_stream.start_time is not None
            else 0.0
        )
        for target in targets:
            absolute_target = stream_start + target
            container.seek(
                int(absolute_target * av.time_base),
                backward=True,
                any_frame=False,
            )
            for frame in container.decode(video_stream):
                if frame.pts is None:
                    continue
                absolute_time = float(frame.pts * frame.time_base)
                if absolute_time >= absolute_target:
                    yield {
                        "timestamp": absolute_time - stream_start,
                        "requested_timestamp": target,
                        "frame": np.ascontiguousarray(
                            frame.to_ndarray(format="bgr24")
                        ),
                    }
                    break


def extract_frames(
    path: Path,
    presentation_seconds: Iterable[float],
) -> list[dict[str, Any]]:
    return list(iter_extract_frames(path, presentation_seconds))
