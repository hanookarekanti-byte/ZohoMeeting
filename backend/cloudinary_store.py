import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import cloudinary
import cloudinary.uploader
from cloudinary.exceptions import Error as CloudinaryError
from dotenv import load_dotenv

from project_config import get_ffmpeg_bin


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

CLOUDINARY_SEGMENT_LIMIT_BYTES = 95_000_000


def configure_cloudinary() -> None:
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()
    if not cloud_name or not api_key or not api_secret:
        raise RuntimeError(
            "Cloudinary credentials are missing. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET in .env."
        )
    cloudinary.config(
        cloud_name=cloud_name,
        api_key=api_key,
        api_secret=api_secret,
        secure=True,
    )


def _probe_duration(video_path: Path) -> float:
    ffmpeg_bin = get_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise RuntimeError("FFmpeg and FFprobe are required for video uploads.")

    ffprobe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    ffprobe_path = ffmpeg_bin / ffprobe_name
    if not ffprobe_path.is_file():
        raise RuntimeError("FFprobe was not found: {}".format(ffprobe_path))

    result = subprocess.run(
        [
            str(ffprobe_path),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "FFprobe could not read video duration: {}".format(
                result.stderr.strip() or video_path
            )
        )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("FFprobe returned an invalid video duration.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("The uploaded video has no valid duration.")
    return duration


def _split_video(
    video_path: Path,
    working_dir: Path,
    *,
    max_segment_bytes: int = CLOUDINARY_SEGMENT_LIMIT_BYTES,
) -> tuple[list[Path], list[float], float]:
    duration = _probe_duration(video_path)
    working_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = int(max_segment_bytes * 0.85)
    segment_count = max(
        2,
        math.ceil(video_path.stat().st_size / target_bytes),
    )
    ffmpeg_bin = get_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise RuntimeError("FFmpeg is required to split large video uploads.")
    ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    ffmpeg_path = ffmpeg_bin / ffmpeg_name
    if not ffmpeg_path.is_file():
        raise RuntimeError("FFmpeg was not found: {}".format(ffmpeg_path))

    for _ in range(10):
        for old_part in working_dir.glob("part-*.mp4"):
            old_part.unlink()
        pattern = working_dir / "part-%04d.mp4"
        result = subprocess.run(
            [
                str(ffmpeg_path),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c",
                "copy",
                "-f",
                "segment",
                "-segment_time",
                str(duration / segment_count),
                "-reset_timestamps",
                "1",
                "-segment_format",
                "mp4",
                "-segment_format_options",
                "movflags=+faststart",
                str(pattern),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "FFmpeg could not split the video: {}".format(
                    result.stderr.strip() or video_path
                )
            )

        parts = sorted(working_dir.glob("part-*.mp4"))
        if not parts:
            raise RuntimeError("FFmpeg produced no video segments.")
        largest_size = max(part.stat().st_size for part in parts)
        if largest_size <= max_segment_bytes:
            durations = [_probe_duration(part) for part in parts]
            return parts, durations, duration

        segment_count = max(
            segment_count + 1,
            math.ceil(
                segment_count * largest_size / max_segment_bytes * 1.15
            ),
        )

    raise RuntimeError(
        "Could not split the video into segments under {} bytes. "
        "Check the source video's keyframe spacing and bitrate.".format(
            max_segment_bytes
        )
    )


def upload_manual_video(video_path: Path, public_id: str) -> dict:
    configure_cloudinary()
    try:
        return cloudinary.uploader.upload(
            str(video_path),
            resource_type="video",
            public_id=f"meetingiq/manual/{public_id}",
            overwrite=True,
            unique_filename=False,
            use_filename=False,
        )
    except CloudinaryError as exc:
        raise RuntimeError(f"Cloudinary video upload failed: {exc}") from exc


def delete_manual_video_segments(segments: list[dict]) -> None:
    configure_cloudinary()
    failures = []
    for segment in segments:
        public_id = segment.get("cloudinary_public_id")
        if not public_id:
            continue
        try:
            result = cloudinary.uploader.destroy(
                public_id,
                resource_type="video",
                invalidate=True,
            )
            if result.get("result") not in {"ok", "not found"}:
                failures.append(
                    "{}: {}".format(public_id, result.get("result"))
                )
        except CloudinaryError as exc:
            failures.append("{}: {}".format(public_id, exc))
    if failures:
        raise RuntimeError(
            "Could not remove all uploaded Cloudinary segments: {}".format(
                "; ".join(failures)
            )
        )


def upload_manual_video_segments(video_path: Path, public_id: str) -> dict:
    source_duration = _probe_duration(video_path)
    segment_files = []
    segment_durations = []
    with tempfile.TemporaryDirectory(prefix="meetingiq-cloudinary-") as temp_dir:
        if video_path.stat().st_size > CLOUDINARY_SEGMENT_LIMIT_BYTES:
            segment_files, segment_durations, source_duration = _split_video(
                video_path,
                Path(temp_dir),
            )
        else:
            segment_files = [video_path]
            segment_durations = [source_duration]

        uploaded_segments = []
        segment_start = 0.0
        try:
            for index, (segment_path, segment_duration) in enumerate(
                zip(segment_files, segment_durations),
                start=0,
            ):
                upload_result = upload_manual_video(
                    segment_path,
                    "{}_part_{:04d}".format(public_id, index + 1),
                )
                uploaded_public_id = upload_result.get("public_id")
                secure_url = upload_result.get("secure_url")
                if not uploaded_public_id or not secure_url:
                    raise RuntimeError(
                        "Cloudinary did not return a public ID and secure URL "
                        "for segment {}.".format(index + 1)
                    )
                segment_end = segment_start + segment_duration
                uploaded_segments.append({
                    "segment_index": index,
                    "segment_start_seconds": segment_start,
                    "segment_end_seconds": segment_end,
                    "cloudinary_public_id": uploaded_public_id,
                    "cloudinary_url": secure_url,
                    "source_duration_seconds": source_duration,
                    "metadata": {
                        "bytes": segment_path.stat().st_size,
                    },
                })
                segment_start = segment_end
        except Exception as exc:
            try:
                delete_manual_video_segments(uploaded_segments)
            except RuntimeError as cleanup_error:
                raise RuntimeError(
                    "Cloudinary segment upload failed: {}; cleanup also failed: {}"
                    .format(exc, cleanup_error)
                ) from exc
            raise RuntimeError(
                "Cloudinary segment upload failed: {}".format(exc)
            ) from exc

    first_segment = uploaded_segments[0]
    return {
        "public_id": (
            first_segment["cloudinary_public_id"]
            if len(uploaded_segments) == 1
            else None
        ),
        "secure_url": (
            first_segment["cloudinary_url"]
            if len(uploaded_segments) == 1
            else None
        ),
        "source_duration_seconds": source_duration,
        "segments": uploaded_segments,
    }


def _download_manual_video_segment(segment: dict, destination: Path) -> None:
    url = str(segment.get("cloudinary_url") or "").strip()
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname != "res.cloudinary.com":
        raise ValueError("Cloudinary returned an invalid video segment URL.")

    total_bytes = 0
    with urlopen(url, timeout=120) as response:
        final_url = urlparse(response.geturl())
        if (
            final_url.scheme != "https"
            or final_url.hostname != "res.cloudinary.com"
        ):
            raise ValueError("Cloudinary redirected to an invalid video URL.")
        with destination.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > CLOUDINARY_SEGMENT_LIMIT_BYTES:
                    raise RuntimeError(
                        "Downloaded Cloudinary segment exceeds the configured "
                        "segment size limit."
                    )
                output.write(chunk)

    with destination.open("rb") as downloaded:
        header = downloaded.read(8)
    if len(header) < 8 or header[4:8] != b"ftyp":
        raise RuntimeError("Downloaded Cloudinary segment is not a valid MP4.")


@contextmanager
def materialize_manual_video_segments(segments: list[dict]):
    if not segments:
        raise ValueError("No Cloudinary video segments were provided.")

    ordered_segments = sorted(
        segments,
        key=lambda segment: int(segment["segment_index"]),
    )
    segment_indices = [
        int(segment["segment_index"])
        for segment in ordered_segments
    ]
    if segment_indices != list(range(len(ordered_segments))):
        raise ValueError("Cloudinary video segments are missing or duplicated.")

    with tempfile.TemporaryDirectory(
        prefix="meetingiq-cloudinary-processing-",
    ) as temp_dir:
        working_dir = Path(temp_dir)
        downloaded_segments = []
        for segment in ordered_segments:
            segment_path = working_dir / "part-{:04d}.mp4".format(
                int(segment["segment_index"]) + 1
            )
            _download_manual_video_segment(segment, segment_path)
            downloaded_segments.append(segment_path)

        if len(downloaded_segments) == 1:
            yield downloaded_segments[0]
            return

        ffmpeg_bin = get_ffmpeg_bin()
        if ffmpeg_bin is None:
            raise RuntimeError("FFmpeg is required to join Cloudinary segments.")
        ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        ffmpeg_path = ffmpeg_bin / ffmpeg_name
        if not ffmpeg_path.is_file():
            raise RuntimeError("FFmpeg was not found: {}".format(ffmpeg_path))

        concat_path = working_dir / "segments.txt"
        concat_path.write_text(
            "".join(
                "file '{}'\n".format(segment_path.name)
                for segment_path in downloaded_segments
            ),
            encoding="utf-8",
        )
        joined_path = working_dir / "reassembled.mp4"
        result = subprocess.run(
            [
                str(ffmpeg_path),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(joined_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3600,
            cwd=working_dir,
        )
        if result.returncode != 0 or not joined_path.is_file():
            raise RuntimeError(
                "FFmpeg could not reassemble Cloudinary segments: {}".format(
                    result.stderr.strip() or "no output file was created"
                )
            )

        yield joined_path
