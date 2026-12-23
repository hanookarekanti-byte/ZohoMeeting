import math
import shutil
import subprocess
from pathlib import Path


def video_duration_seconds(video_path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to determine video duration.")

    format_result = subprocess.run(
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
        capture_output=True,
        text=True,
        check=True,
    )
    try:
        duration = float(format_result.stdout.strip())
    except ValueError:
        duration = 0.0
    if math.isfinite(duration) and duration > 0:
        return duration

    packet_result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    duration = 0.0
    for line in packet_result.stdout.splitlines():
        fields = line.split(",")
        try:
            packet_start = float(fields[0])
        except (IndexError, ValueError):
            continue
        if not math.isfinite(packet_start):
            continue
        packet_end = packet_start
        if len(fields) > 1:
            try:
                packet_duration = float(fields[1])
            except ValueError:
                packet_duration = 0.0
            if math.isfinite(packet_duration) and packet_duration > 0:
                packet_end += packet_duration
        duration = max(duration, packet_end)

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(
            "Could not determine a valid video duration from format or packet timestamps."
        )
    return duration
