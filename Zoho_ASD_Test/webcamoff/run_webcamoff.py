import argparse
import inspect
import json
import math
import re
import sys
from pathlib import Path

from stages.speaker_resolution import reconcile_names, resolve_segments
from stages.tile_candidates import detect_tile_candidates


ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = ROOT / "input" / "meeting.mp4"
DEFAULT_DIARIZATION = ROOT / "final" / "final_diarization.json"
DEFAULT_OUTPUT = ROOT / "output" / "speaker_identification"
SAMPLE_INTERVAL = 0.5
OCR_CONFIDENCE_THRESHOLD = 0.9
OBSERVATION_ANALYSIS_VERSION = 8
PARTICIPANT_SIDEBAR_X_RATIO = 0.72
SCREEN_SHARE_MIN_SHARED_LINES = 8
EXCLUDED_LABELS = {
    "share", "screen", "browser", "document", "editor", "meeting",
    "participants", "chat", "recording", "more", "settings", "unknown",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Identify webcam-off diarized turns from mic states and weak "
            "participant-tile prominence."
        )
    )
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--diarization", type=Path, default=DEFAULT_DIARIZATION)
    parser.add_argument(
        "--start", type=float, default=0.0,
        help="Window start in seconds (default: start of video).",
    )
    parser.add_argument(
        "--end", type=float, default=None,
        help="Window end in seconds (default: last video frame).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def _video_last_frame_timestamp(video_path):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required to determine the video duration."
        ) from error

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open video: {}".format(video_path))
    try:
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frames_per_second = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()

    if (
        not math.isfinite(frame_count)
        or not math.isfinite(frames_per_second)
        or frame_count < 1
        or frames_per_second <= 0
    ):
        raise RuntimeError(
            "Could not determine the duration of video: {}".format(video_path)
        )
    return (frame_count - 1) / frames_per_second


def _load_segments(path, start, end):
    with path.open("r", encoding="utf-8-sig") as file:
        segments = json.load(file)
    if not isinstance(segments, list):
        raise ValueError("Diarization JSON must contain a list of segments.")

    selected = []
    available_start = None
    available_end = None
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError("Diarization segment {} must be an object.".format(index))
        missing = {"start", "end", "speaker_id", "text"} - set(segment)
        if missing:
            raise ValueError(
                "Diarization segment {} is missing fields: {}".format(
                    index, sorted(missing)
                )
            )
        try:
            segment_start = float(segment["start"])
            segment_end = float(segment["end"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Diarization segment {} has invalid timestamps.".format(index)
            ) from error
        if (
            not math.isfinite(segment_start)
            or not math.isfinite(segment_end)
            or segment_start < 0
            or segment_end <= segment_start
        ):
            raise ValueError(
                "Diarization segment {} has an invalid time range.".format(index)
            )
        if not isinstance(segment["speaker_id"], str) or not segment["speaker_id"].strip():
            raise ValueError(
                "Diarization segment {} has an invalid speaker_id.".format(index)
            )
        if not isinstance(segment["text"], str):
            raise ValueError(
                "Diarization segment {} has invalid text.".format(index)
            )
        available_start = (
            segment_start if available_start is None
            else min(available_start, segment_start)
        )
        available_end = (
            segment_end if available_end is None
            else max(available_end, segment_end)
        )
        if segment_start < end and segment_end > start:
            selected.append(segment)
    if not selected:
        raise ValueError(
            "No diarized speech segments overlap {:.3f}-{:.3f}s. "
            "This file covers {:.3f}-{:.3f}s.".format(
                start, end, available_start, available_end
            )
        )
    return selected


def _sample_times(segments, window_start, window_end):
    times = set()
    for segment in segments:
        start = max(float(segment["start"]), window_start)
        end = min(float(segment["end"]), window_end)
        timestamp = start
        while timestamp <= end:
            times.add(round(timestamp, 3))
            timestamp += SAMPLE_INTERVAL
        times.add(round((start + end) / 2.0, 3))
        times.add(round(end, 3))
    return sorted(times)


def _normalise_ocr_result(raw_result):
    if not raw_result:
        return []
    if not isinstance(raw_result, (list, tuple, dict)) and hasattr(raw_result, "__iter__"):
        raw_result = list(raw_result)
        if not raw_result:
            return []

    def normalise_prediction(prediction):
        if isinstance(prediction, dict):
            payload = prediction
        else:
            serialized = getattr(prediction, "json", None)
            if callable(serialized):
                serialized = serialized()
            if isinstance(serialized, str):
                serialized = json.loads(serialized)
            if isinstance(serialized, dict):
                payload = serialized
            else:
                payload = getattr(prediction, "__dict__", {})
        payload = payload.get("res", payload)
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        polygons = payload.get("rec_polys")
        if polygons is None:
            polygons = payload.get("dt_polys", [])
        if not (len(texts) == len(scores) == len(polygons)):
            raise RuntimeError(
                "PaddleOCR returned mismatched text, score, and polygon results."
            )
        lines = []
        for text, confidence, polygon in zip(texts, scores, polygons):
            xs = [float(point[0]) for point in polygon]
            ys = [float(point[1]) for point in polygon]
            if not xs or not ys:
                raise RuntimeError("PaddleOCR returned an empty text polygon.")
            lines.append({
                "text": str(text).strip(),
                "confidence": float(confidence),
                "bounds": (min(xs), min(ys), max(xs), max(ys)),
            })
        return lines

    if isinstance(raw_result, (list, tuple)) and raw_result:
        first = raw_result[0]
        if isinstance(first, dict) or hasattr(first, "json"):
            return [
                line
                for prediction in raw_result
                for line in normalise_prediction(prediction)
            ]
        parsed = first
    elif isinstance(raw_result, dict) or hasattr(raw_result, "json"):
        return normalise_prediction(raw_result)
    else:
        parsed = raw_result

    lines = []
    for item in parsed or []:
        try:
            polygon, (text, confidence) = item
            xs = [point[0] for point in polygon]
            ys = [point[1] for point in polygon]
            lines.append({
                "text": str(text).strip(),
                "confidence": float(confidence),
                "bounds": (min(xs), min(ys), max(xs), max(ys)),
            })
        except (TypeError, ValueError, IndexError):
            continue
    return lines


def _create_ocr(PaddleOCR, model_dir):
    parameters = inspect.signature(PaddleOCR).parameters
    if "use_textline_orientation" in parameters:
        options = {
            "use_textline_orientation": True,
            "lang": "en",
        }
        if "use_doc_orientation_classify" in parameters:
            options["use_doc_orientation_classify"] = False
        if "use_doc_unwarping" in parameters:
            options["use_doc_unwarping"] = False
    elif "use_angle_cls" in parameters:
        options = {
            "use_angle_cls": True,
            "lang": "en",
            "det_model_dir": str(model_dir / "det"),
            "rec_model_dir": str(model_dir / "rec"),
            "cls_model_dir": str(model_dir / "cls"),
        }
        if "show_log" in parameters:
            options["show_log"] = False
    else:
        raise RuntimeError(
            "Unsupported PaddleOCR API: no orientation option was found."
        )
    return PaddleOCR(**options)


def _run_ocr(ocr, image):
    if hasattr(ocr, "predict"):
        return _normalise_ocr_result(ocr.predict(image))
    return _normalise_ocr_result(ocr.ocr(image, cls=True))


def _valid_participant_label(text):
    cleaned = " ".join(text.split()).strip(" -|:")
    words = cleaned.casefold().split()
    if not cleaned or len(cleaned) > 48:
        return None
    if any(word.strip(".,:;") in EXCLUDED_LABELS for word in words):
        return None
    if re.fullmatch(r"speaker(?:[_\s-]*(?:\d+|unknown))", cleaned, re.IGNORECASE):
        return None
    if sum(character.isalpha() for character in cleaned) < 2:
        return None
    return cleaned


def _mic_icon_bounds(cv2, image, bounds, name):
    x1, y1, x2, y2 = bounds
    height, width = image.shape[:2]
    scale = width / 1920.0
    text_width = cv2.getTextSize(
        name,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45 * scale,
        max(1, int(round(scale))),
    )[0][0]
    center_y = int(round((y1 + y2) / 2.0))
    icon_left = int(round(x1 + text_width + 8 * scale))
    icon_width = max(12, int(round(22 * scale)))
    icon_half_height = max(8, int(round(12 * scale)))
    icon_bottom_extent = max(9, int(round(13 * scale)))
    return (
        max(0, icon_left),
        max(0, center_y - icon_half_height),
        min(width, icon_left + icon_width),
        min(height, center_y + icon_bottom_extent),
    )


def _classify_mic_icon(cv2, image, bounds, name):
    """Conservative icon check: unrecognized or occluded symbols stay unknown."""
    left, top, right, bottom = _mic_icon_bounds(cv2, image, bounds, name)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return "unknown", 0.0, "icon_crop_missing"

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = image.shape[1] / 1920.0
    _, binary = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY)
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        binary, 8
    )
    components = [
        component_stats[index]
        for index in range(1, component_count)
        if component_stats[index, cv2.CC_STAT_AREA] >= max(10, int(12 * scale**2))
    ]
    mic_glyph = any(
        component[cv2.CC_STAT_LEFT] <= max(10, int(round(10 * scale)))
        and component[cv2.CC_STAT_HEIGHT] >= max(10, int(round(10 * scale)))
        and component[cv2.CC_STAT_WIDTH] >= max(6, int(round(6 * scale)))
        and component[cv2.CC_STAT_WIDTH]
        / float(component[cv2.CC_STAT_HEIGHT]) <= 0.9
        for component in components
    )
    camera_glyph = any(
        component[cv2.CC_STAT_WIDTH] >= max(12, int(round(12 * scale)))
        and component[cv2.CC_STAT_HEIGHT] >= max(10, int(round(10 * scale)))
        and component[cv2.CC_STAT_WIDTH]
        / float(component[cv2.CC_STAT_HEIGHT]) >= 0.9
        and component[cv2.CC_STAT_AREA] >= max(30, int(30 * scale**2))
        for component in components
    )

    diagonal = False
    vertical = False
    horizontal = False
    edges = cv2.Canny(gray, 35, 110)
    for threshold in (3, 4):
        lines = cv2.HoughLinesP(
            edges, 1, 3.141592653589793 / 180, threshold,
            minLineLength=3, maxLineGap=2
        )
        if lines is None:
            continue
        for line in lines[:, 0]:
            dx = abs(int(line[2]) - int(line[0]))
            dy = abs(int(line[3]) - int(line[1]))
            if dx >= 3 and dy >= 3 and 0.4 <= dx / float(dy) <= 2.5:
                diagonal = True
            elif dy >= 3 and dx <= 3:
                vertical = True
            elif dx >= 3 and dy <= 3:
                horizontal = True

    if mic_glyph:
        if diagonal:
            return "muted", 0.9, "mic_symbol_with_mute_slash"
        return "unmuted", 0.9, "mic_symbol_without_mute_slash"
    if camera_glyph:
        return "unmuted", 0.9, "camera_icon_without_mic_icon"
    if diagonal and (vertical or horizontal):
        return "unknown", 0.0, "ambiguous_slash_without_mic_icon"
    if vertical and horizontal and not diagonal:
        return "unknown", 0.0, "ambiguous_symbol_without_mic_icon"
    return "unknown", 0.0, "ambiguous_mic_icon"


def _screen_share_sidebar_candidate(participants, ocr_lines, width, height):
    label_bounds = [
        participant["label_bounds"] for participant in participants
    ]
    shared_content_line_count = 0
    for line in ocr_lines:
        if line.get("confidence", 0.0) < OCR_CONFIDENCE_THRESHOLD:
            continue
        x1, y1, x2, y2 = line["bounds"]
        if x2 > width * PARTICIPANT_SIDEBAR_X_RATIO:
            continue
        overlaps_participant_label = any(
            min(x2, px2) > max(x1, px1)
            and min(y2, py2) > max(y1, py1)
            for px1, py1, px2, py2 in label_bounds
        )
        if not overlaps_participant_label:
            shared_content_line_count += 1

    sidebar_prominence = None
    if shared_content_line_count >= SCREEN_SHARE_MIN_SHARED_LINES:
        sidebar_participants = [
            participant for participant in participants
            if (
                participant["label_bounds"][0]
                >= width * PARTICIPANT_SIDEBAR_X_RATIO
            )
        ]
        if sidebar_participants:
            vertical_centers = [
                (
                    (
                        participant["label_bounds"][1]
                        + participant["label_bounds"][3]
                    ) / 2.0,
                    participant,
                )
                for participant in sidebar_participants
            ]
            top_y = min(center_y for center_y, _ in vertical_centers)
            top_row = [
                participant
                for center_y, participant in vertical_centers
                if center_y - top_y <= max(30.0, height * 0.03)
            ]
            below_top_row = [
                participant
                for center_y, participant in vertical_centers
                if center_y - top_y >= height * 0.09
            ]
            if len(top_row) == 1 and len(below_top_row) >= 3:
                sidebar_prominence = top_row[0]["name"]

    return shared_content_line_count, sidebar_prominence


def _detect_layout_prominence(cv2, image, participants, ocr_lines):
    height, width = image.shape[:2]
    shared_content_line_count, sidebar_prominence = (
        _screen_share_sidebar_candidate(
            participants, ocr_lines, width, height
        )
    )
    screen_share_layout = (
        shared_content_line_count >= SCREEN_SHARE_MIN_SHARED_LINES
    )

    boxes, _, _ = detect_tile_candidates(cv2, image)
    central_tiles = []
    for x, y, box_width, box_height in boxes:
        center_x = x + box_width / 2.0
        if not width * 0.25 <= center_x <= width * 0.75:
            continue

        box_bottom = y + box_height
        bottom_margin = max(30.0, box_height * 0.08)
        candidate_labels = []
        for participant in participants:
            left, top, right, bottom = participant["label_bounds"]
            label_center_y = (top + bottom) / 2.0
            horizontal_overlap = min(right, x + box_width) - max(left, x)
            if (
                horizontal_overlap > 0
                and y + box_height * 0.1 <= label_center_y <= box_bottom + bottom_margin
            ):
                candidate_labels.append(participant)

        if len(candidate_labels) != 1:
            continue
        participant = candidate_labels[0]
        label_center_y = (
            participant["label_bounds"][1] + participant["label_bounds"][3]
        ) / 2.0
        if box_bottom - label_center_y > bottom_margin:
            continue

        area_ratio = box_width * box_height / float(width * height)
        central_tiles.append({
            "name": participant["name"],
            "bounds": [x, y, x + box_width, box_bottom],
            "area_ratio": area_ratio,
        })

    central_prominence = None
    central_tiles.sort(key=lambda tile: tile["area_ratio"], reverse=True)
    if central_tiles:
        largest = central_tiles[0]
        second_area = (
            central_tiles[1]["area_ratio"] if len(central_tiles) > 1 else 0.0
        )
        if (
            largest["area_ratio"] >= 0.18
            and largest["area_ratio"] >= second_area * 1.8
        ):
            central_prominence = largest

    if screen_share_layout and sidebar_prominence:
        candidate_name = sidebar_prominence
        reason = "screen_share_top_sidebar_tile"
        tile_bounds = None
    elif not screen_share_layout and central_prominence:
        candidate_name = central_prominence["name"]
        reason = "large_center_participant_tile"
        tile_bounds = central_prominence["bounds"]
    else:
        candidate_name = None
        reason = "no_unique_prominent_participant_tile"
        tile_bounds = None

    return {
        "mode": "screen_share" if screen_share_layout else "participant_layout",
        "candidate_name": candidate_name,
        "reason": reason,
        "confidence": 0.55 if candidate_name else 0.0,
        "tile_bounds": tile_bounds,
        "shared_content_line_count": shared_content_line_count,
        "matched_center_tiles": central_tiles,
    }


def _observe_frame(cv2, image, timestamp, ocr):
    lines = _run_ocr(ocr, image)
    height, width = image.shape[:2]
    participants = []
    for line in lines:
        name = _valid_participant_label(line["text"])
        if not name or line["confidence"] < OCR_CONFIDENCE_THRESHOLD:
            continue
        mic_icon_bounds = _mic_icon_bounds(cv2, image, line["bounds"], name)
        state, state_confidence, state_reason = _classify_mic_icon(
            cv2, image, line["bounds"], name
        )
        participants.append({
            "name": name,
            "ocr_confidence": line["confidence"],
            "mic_state": state,
            "mic_confidence": state_confidence,
            "mic_reason": state_reason,
            "label_bounds": [round(value, 1) for value in line["bounds"]],
            "mic_icon_bounds": list(mic_icon_bounds),
        })
    ocr_lines = [
        {
            "text": line["text"],
            "confidence": line["confidence"],
            "bounds": [round(value, 1) for value in line["bounds"]],
        }
        for line in lines
    ]
    sidebar_participants = [
        participant for participant in participants
        if participant["label_bounds"][0]
        >= width * PARTICIPANT_SIDEBAR_X_RATIO
    ]
    shared_content_line_count, sidebar_prominence = _screen_share_sidebar_candidate(
        sidebar_participants, ocr_lines, width, height
    )
    screen_share_layout = (
        shared_content_line_count >= SCREEN_SHARE_MIN_SHARED_LINES
    )
    share_banner_visible = any(
        "stop sharing" in line["text"].casefold()
        or "sharing your screen" in line["text"].casefold()
        for line in ocr_lines
    )
    if share_banner_visible or screen_share_layout or sidebar_prominence:
        participants = sidebar_participants
    return {
        "timestamp": timestamp,
        "frame_size": {"width": width, "height": height},
        "participants": participants,
        "ocr_lines": ocr_lines,
        "layout_cue": _detect_layout_prominence(
            cv2, image, participants, ocr_lines
        ),
    }


def _write_observation_checkpoint(path, video_path, observations, failures):
    stat = video_path.stat()
    payload = {
        "video": str(video_path.resolve()),
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "analysis_version": OBSERVATION_ANALYSIS_VERSION,
        "observations": observations,
        "failed_timestamps": failures,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary_path.replace(path)


def _collect_observations(video_path, timestamps, checkpoint_path):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required. Install the webcamoff dependencies before running."
        ) from error
    stat = video_path.stat()
    cached_observations = []
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as file:
            checkpoint = json.load(file)
        if (
            checkpoint.get("video") == str(video_path.resolve())
            and checkpoint.get("video_size") == stat.st_size
            and checkpoint.get("video_mtime_ns") == stat.st_mtime_ns
            and checkpoint.get(
                "analysis_version", checkpoint.get("mic_classifier_version")
            ) == OBSERVATION_ANALYSIS_VERSION
        ):
            cached_observations = checkpoint.get("observations", [])
    cached_by_time = {
        round(item["timestamp"], 3): item for item in cached_observations
    }
    pending = [timestamp for timestamp in timestamps if timestamp not in cached_by_time]
    if not pending:
        return [cached_by_time[timestamp] for timestamp in timestamps]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video: {}".format(video_path))
    observations_by_time = dict(cached_by_time)
    failures = []
    try:
        ocr = None
        if pending:
            try:
                from paddleocr import PaddleOCR
            except ImportError as error:
                raise RuntimeError(
                    "PaddleOCR is required. Install the webcamoff dependencies "
                    "before running."
                ) from error
            model_dir = ROOT / "models"
            ocr = _create_ocr(PaddleOCR, model_dir)

        for index, timestamp in enumerate(pending):
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            success, image = cap.read()
            if not success or image is None:
                failures.append(timestamp)
            else:
                observations_by_time[timestamp] = _observe_frame(
                    cv2, image, timestamp, ocr
                )
            if (index + 1) % 10 == 0:
                print("OCR frames processed: {}/{}".format(index + 1, len(pending)))
                _write_observation_checkpoint(
                    checkpoint_path, video_path,
                    list(observations_by_time.values()), failures
                )
    finally:
        cap.release()
        _write_observation_checkpoint(
            checkpoint_path, video_path,
            list(observations_by_time.values()), failures
        )

    if failures:
        raise RuntimeError(
            "Could not decode {} sampled video frame(s); first failures: {}".format(
                len(failures), failures[:10]
            )
        )
    return [observations_by_time[timestamp] for timestamp in timestamps]


def run(args):
    if not args.video.is_file():
        raise FileNotFoundError("Video not found: {}".format(args.video))
    if not args.diarization.is_file():
        raise FileNotFoundError("Diarization JSON not found: {}".format(args.diarization))

    window_start = args.start
    window_end = (
        args.end
        if args.end is not None
        else _video_last_frame_timestamp(args.video)
    )
    if (
        not math.isfinite(window_start)
        or not math.isfinite(window_end)
        or window_start < 0
        or window_end <= window_start
    ):
        raise ValueError(
            "Require 0 <= --start < --end; video ends at {:.3f}s.".format(
                window_end
            )
        )

    segments = _load_segments(args.diarization, window_start, window_end)
    timestamps = _sample_times(segments, window_start, window_end)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observations_path = args.output_dir / "frame_observations_checkpoint.json"
    observations = _collect_observations(
        args.video, timestamps, observations_path
    )
    name_diagnostics = reconcile_names(observations)
    previous_layout = None
    layout_changes = []
    for observation in observations:
        layout = sorted(
            (
                participant["name"],
                tuple(participant["label_bounds"]),
            )
            for participant in observation["participants"]
        )
        observation["layout_changed"] = layout != previous_layout
        if observation["layout_changed"]:
            layout_changes.append({
                "timestamp": observation["timestamp"],
                "participants": layout,
            })
        previous_layout = layout
    output, resolution_diagnostics = resolve_segments(segments, observations)

    output_path = args.output_dir / "segments_with_speaker_names.json"
    diagnostics_path = args.output_dir / "speaker_identification_diagnostics.json"
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    diagnostics = {
        "video": str(args.video.resolve()),
        "diarization": str(args.diarization.resolve()),
        "window": {"start": window_start, "end": window_end},
        "sampling_interval_seconds": SAMPLE_INTERVAL,
        "ocr_confidence_threshold": OCR_CONFIDENCE_THRESHOLD,
        "observations": observations,
        "layout_changes": layout_changes,
        "name_resolution": name_diagnostics,
        "resolution": resolution_diagnostics,
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Segments:", len(output))
    print("Frames inspected:", len(observations))
    print("Window: {:.3f}-{:.3f}s".format(window_start, window_end))
    print("Output:", output_path)
    print("Diagnostics:", diagnostics_path)
    return output_path, diagnostics_path


def main(argv=None):
    try:
        run(parse_args(argv))
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
