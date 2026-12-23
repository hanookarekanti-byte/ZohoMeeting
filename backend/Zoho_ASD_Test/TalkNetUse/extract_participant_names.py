import argparse
import json
import os
import re
from math import ceil
from pathlib import Path

import cv2

import config


SAMPLE_INTERVAL = 2.0
MIN_CONFIDENCE = 0.5
GRID_COLUMNS = 4


def _configure_paddle_device():
    import paddle

    requested_device = os.environ.get(
        "ZOHOMEETINGIQ_DEVICE",
        "auto",
    ).strip().lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("ZOHOMEETINGIQ_DEVICE must be auto, cpu, or cuda.")

    paddle_device = paddle.device
    has_cuda = (
        paddle_device.is_compiled_with_cuda()
        and paddle_device.cuda.device_count() > 0
    )
    if requested_device == "cuda" and not has_cuda:
        raise RuntimeError(
            "ZOHOMEETINGIQ_DEVICE=cuda was requested, but PaddlePaddle "
            "has no usable CUDA device."
        )
    selected_device = (
        "gpu:0"
        if requested_device == "cuda"
        or (requested_device == "auto" and has_cuda)
        else "cpu"
    )
    paddle_device.set_device(selected_device)
    print("PaddleOCR device: {}".format(selected_device), flush=True)
    return selected_device


def _create_ocr_engine():
    model_cache = Path(
        getattr(config, "PADDLE_PDX_CACHE_HOME", config.MODEL_CACHE_DIR / "paddlex")
    )
    model_cache.mkdir(parents=True, exist_ok=True)
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(model_cache)

    _configure_paddle_device()
    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def normalize_name_text(raw_text):
    text = " ".join(str(raw_text).replace("|", " ").split())
    text = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", " ", text)
    text = text.strip(" \t\r\n.,;:")
    if text.islower() or text.isupper():
        text = text.title()
    return text


def extract_detections(results, min_confidence=MIN_CONFIDENCE):
    detections = []
    title_only_labels = {
        "cr",
        "councillor",
        "councilor",
        "dr",
        "mr",
        "mrs",
        "ms",
    }

    for result in results:
        payload = getattr(result, "json", result)
        if not isinstance(payload, dict):
            continue
        payload = payload.get("res", payload)
        if not isinstance(payload, dict):
            continue

        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        if not isinstance(texts, (list, tuple)):
            continue
        if not isinstance(scores, (list, tuple)):
            continue

        for raw_text, raw_score in zip(texts, scores):
            text = normalize_name_text(raw_text)
            try:
                confidence = float(raw_score)
            except (TypeError, ValueError):
                continue
            if not text or confidence < min_confidence:
                continue
            if text.casefold() in title_only_labels:
                continue
            if not any(character.isalpha() for character in text):
                continue

            detections.append({
                "text": text,
                "confidence": round(confidence, 3),
            })

    return detections


def _nameplate_crop(frame, face, frame_width, frame_height):
    tile_width = frame_width / GRID_COLUMNS
    tile_height = tile_width * 9.0 / 16.0
    rows = max(1, ceil(frame_height / tile_height))
    tile_height = frame_height / rows

    center_x = (float(face["x1"]) + float(face["x2"])) / 2.0
    center_y = (float(face["y1"]) + float(face["y2"])) / 2.0
    column = min(
        GRID_COLUMNS - 1,
        max(0, int(center_x / tile_width)),
    )
    row = min(rows - 1, max(0, int(center_y / tile_height)))

    horizontal_padding = 12
    left = max(0, round(column * tile_width) - horizontal_padding)
    right = min(
        frame_width,
        round((column + 1) * tile_width) + horizontal_padding,
    )
    top = round(row * tile_height)
    bottom = min(frame_height, round((row + 1) * tile_height))
    label_height = max(28, round(tile_height * 0.20))
    label_top = max(top, bottom - label_height)
    return frame[label_top:bottom, left:right]


def _is_picture_in_picture_face(face, frame_width, frame_height):
    center_x = (float(face["x1"]) + float(face["x2"])) / 2.0
    center_y = (float(face["y1"]) + float(face["y2"])) / 2.0
    return (
        center_x >= frame_width * 0.8
        and center_y <= frame_height * 0.2
    )


def _picture_in_picture_nameplate_crop(
    frame,
    face,
    frame_width,
    frame_height,
):
    face_height = max(1.0, float(face["y2"]) - float(face["y1"]))
    horizontal_padding = max(64, round(face_height * 1.35))
    left = max(0, round(float(face["x1"]) - horizontal_padding))
    right = min(frame_width, round(float(face["x2"]) + horizontal_padding))
    top = max(0, round(float(face["y1"]) - face_height * 0.15))
    bottom = min(frame_height, round(float(face["y2"]) + face_height * 0.75))
    return frame[top:bottom, left:right]


def _clamp_end_to_frame_duration(end_seconds, duration, fps):
    if end_seconds <= duration:
        return end_seconds

    rounding_tolerance = 3.0 / fps
    if end_seconds - duration > rounding_tolerance:
        raise ValueError(
            f"OCR end time ({end_seconds:.3f}s) exceeds "
            f"video duration ({duration:.3f}s)."
        )
    return duration


def extract_participant_names(
    video_path=None,
    start_seconds=0.0,
    end_seconds=None,
    output_file=None,
    sample_interval=SAMPLE_INTERVAL,
    talknet_report_path=None,
    track_ids=None,
    sample_times=None,
    track_ids_by_time=None,
):
    video_path = Path(video_path or config.VIDEO_PATH)
    output_file = Path(
        output_file
        or config.OUTPUT_DIR / "working" / "participant_names.json"
    )

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    talknet_frames = []
    if talknet_report_path is not None:
        talknet_report_path = Path(talknet_report_path)
        if not talknet_report_path.is_file():
            raise FileNotFoundError(
                f"TalkNet report not found: {talknet_report_path}"
            )
        with open(talknet_report_path, "r", encoding="utf-8-sig") as file:
            talknet_frames = json.load(file).get("frames", [])
    if sample_interval <= 0:
        raise ValueError("sample_interval must be greater than zero.")
    if track_ids is not None:
        track_ids = {str(track_id) for track_id in track_ids}
    if track_ids_by_time is not None:
        track_ids_by_time = {
            round(float(timestamp), 3): {
                str(track_id) for track_id in candidate_ids
            }
            for timestamp, candidate_ids in track_ids_by_time.items()
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS.")

    duration = total_frames / fps
    end_seconds = duration if end_seconds is None else float(end_seconds)
    end_seconds = _clamp_end_to_frame_duration(
        end_seconds,
        duration,
        fps,
    )
    start_seconds = float(start_seconds)
    if start_seconds < 0 or start_seconds >= end_seconds:
        cap.release()
        raise ValueError("OCR start time must be before its end time.")

    print("Using PaddleOCR...")

    sample_time_set = set()
    if sample_times is None:
        current_time = start_seconds
        while current_time < end_seconds:
            sample_time_set.add(round(current_time, 3))
            current_time += sample_interval
    else:
        sample_time_set.update(
            round(float(sample_time), 3)
            for sample_time in sample_times
            if start_seconds <= float(sample_time) < end_seconds
        )
    sample_times = sorted(sample_time_set)
    output = []
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    try:
        ocr_engine = _create_ocr_engine()
        for current_time in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)
            success, frame = cap.read()
            if not success:
                raise RuntimeError(
                    f"Could not read video at {current_time:.3f}s."
                )

            detections = []
            if talknet_frames:
                talknet_frame = min(
                    talknet_frames,
                    key=lambda item: abs(
                        float(item["timestamp_seconds"]) - current_time
                    ),
                )
                if abs(
                    float(talknet_frame["timestamp_seconds"]) - current_time
                ) <= 1.0:
                    sample_track_ids = (
                        track_ids_by_time.get(
                            round(current_time, 3),
                            set(),
                        )
                        if track_ids_by_time is not None
                        else track_ids
                    )
                    candidate_faces = [
                        face
                        for face in talknet_frame.get("faces", [])
                        if (
                            sample_track_ids is None
                            or str(face["track_id"]) in sample_track_ids
                        )
                    ]
                    if candidate_faces:
                        face = max(
                            candidate_faces,
                            key=lambda item: float(item["raw_score"]),
                        )
                        track_id = str(face["track_id"])
                        if _is_picture_in_picture_face(
                            face,
                            frame_width,
                            frame_height,
                        ):
                            crop = _picture_in_picture_nameplate_crop(
                                frame,
                                face,
                                frame_width,
                                frame_height,
                            )
                        else:
                            crop = _nameplate_crop(
                                frame,
                                face,
                                frame_width,
                                frame_height,
                            )
                        if crop.size == 0:
                            continue
                        enlarged = cv2.resize(
                            crop,
                            None,
                            fx=3,
                            fy=3,
                            interpolation=cv2.INTER_CUBIC,
                        )
                        candidates = extract_detections(
                            ocr_engine.predict(enlarged)
                        )
                        if candidates:
                            best = max(
                                candidates,
                                key=lambda item: item["confidence"],
                            )
                            detections.append({
                                "track_id": track_id,
                                "text": best["text"],
                                "confidence": best["confidence"],
                            })
            else:
                detections = extract_detections(
                    ocr_engine.predict(frame)
                )

            output.append({
                "timestamp_seconds": round(current_time, 3),
                "frame_width": frame_width,
                "frame_height": frame_height,
                "detections": detections,
            })
            print(
                f"OCR {current_time:.1f}s | "
                f"{len(output[-1]['detections'])} text regions"
            )
    finally:
        cap.release()

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("Participant OCR output:", output_file)
    return output_file


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract participant names from TalkNet track timestamps."
    )
    parser.add_argument(
        "--request-json",
        type=Path,
        help="JSON request written by the hybrid TalkNet worker.",
    )
    args = parser.parse_args(argv)
    if args.request_json is None:
        extract_participant_names()
        return 0

    request = json.loads(
        args.request_json.read_text(encoding="utf-8-sig")
    )
    if not isinstance(request, dict):
        raise ValueError("Participant OCR request must be a JSON object.")
    cache_home = os.environ.get("PADDLE_PDX_CACHE_HOME", "").strip()
    config.PADDLE_PDX_CACHE_HOME = (
        Path(cache_home).expanduser()
        if cache_home
        else config.MODEL_CACHE_DIR / "paddlex"
    )
    extract_participant_names(
        video_path=Path(request["video_path"]),
        start_seconds=float(request["start_seconds"]),
        end_seconds=float(request["end_seconds"]),
        output_file=Path(request["output_file"]),
        talknet_report_path=Path(request["talknet_report_path"]),
        track_ids=request.get("track_ids"),
        sample_times=request.get("sample_times"),
        track_ids_by_time=request.get("track_ids_by_time"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
