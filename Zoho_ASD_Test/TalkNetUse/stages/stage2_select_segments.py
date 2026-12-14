
import json

import config

from stages.stage1_validate_input import get_video_metadata


def parse_timestamp(value):
    """
    Convert a timestamp into seconds.

    Supported formats:
        00:10       -> 10 seconds
        10:30       -> 10 minutes 30 seconds
        01:10:30    -> 1 hour 10 minutes 30 seconds
        600         -> 600 seconds
    """

    value = str(value).strip()

    if not value:
        raise ValueError("Timestamp cannot be empty.")

    if ":" not in value:
        seconds = float(value)

    else:
        parts = value.split(":")

        if len(parts) == 2:
            minutes, seconds_part = parts

            seconds = (
                int(minutes) * 60
                + float(seconds_part)
            )

        elif len(parts) == 3:
            hours, minutes, seconds_part = parts

            seconds = (
                int(hours) * 3600
                + int(minutes) * 60
                + float(seconds_part)
            )

        else:
            raise ValueError(
                f"Invalid timestamp format: {value}"
            )

    if seconds < 0:
        raise ValueError(
            "Timestamp cannot be negative."
        )

    return seconds


def select_segments(start_time=None, end_time=None):
    """
    Select WhisperX transcript segments overlapping
    the requested video interval.

    If no interval is supplied, select the full video.

    Original segment timestamps are preserved.
    """

    video_path = config.VIDEO_PATH
    json_path = config.WHISPERX_JSON_PATH

    # Read the original WhisperX transcript.
    with open(
        json_path,
        "r",
        encoding="utf-8-sig"
    ) as file:
        segments = json.load(file)

    # Read the actual video duration.
    video_metadata = get_video_metadata(video_path)

    video_duration = video_metadata["duration_seconds"]

    # Default start: beginning of video.
    start_seconds = (
        parse_timestamp(start_time)
        if start_time is not None
        else 0.0
    )

    # Default end: end of video.
    end_seconds = (
        parse_timestamp(end_time)
        if end_time is not None
        else video_duration
    )

    # Validate the requested interval.
    if start_seconds >= end_seconds:
        raise ValueError(
            "Start time must be earlier than end time."
        )

    if end_seconds > video_duration:
        raise ValueError(
            f"Requested end time ({end_seconds:.3f}s) "
            f"exceeds video duration ({video_duration:.3f}s)."
        )

    # Select segments overlapping the interval.
    selected_segments = []

    for segment in segments:

        segment_start = float(segment["start"])
        segment_end = float(segment["end"])

        overlaps = (
            segment_start < end_seconds
            and segment_end > start_seconds
        )

        if overlaps:
            # Preserve original timestamps and fields.
            selected_segments.append(dict(segment))

    if not selected_segments:
        raise ValueError(
            "No transcript segments found in the selected interval."
        )

    # Prepare the selection report.
    report = {
        "stage": "Stage 2 - Time Window Selection",
        "video_path": str(video_path),
        "source_json": str(json_path),
        "video_duration_seconds": video_duration,
        "selected_start_seconds": start_seconds,
        "selected_end_seconds": end_seconds,
        "selected_duration_seconds": (
            end_seconds - start_seconds
        ),
        "selection_mode": (
            "full_video"
            if start_time is None and end_time is None
            else "custom_time_window"
        ),
        "original_segment_count": len(segments),
        "selected_segment_count": len(selected_segments),
        "first_selected_segment_start": (
            selected_segments[0]["start"]
        ),
        "last_selected_segment_end": (
            selected_segments[-1]["end"]
        )
    }

    # Create output directory.
    output_dir = config.OUTPUT_DIR / "working"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save selected transcript segments.
    segments_output = (
        output_dir / "selected_segments.json"
    )

    with open(
        segments_output,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            selected_segments,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save report.
    report_output = (
        output_dir / "stage2_selection_report.json"
    )

    report["selected_segments_file"] = str(
        segments_output
    )

    report["report_file"] = str(
        report_output
    )

    with open(
        report_output,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return report
