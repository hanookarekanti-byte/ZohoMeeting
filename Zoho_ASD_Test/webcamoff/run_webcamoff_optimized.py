import argparse
import copy
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import run_webcamoff as baseline
from stages.speaker_resolution import reconcile_names, resolve_segments


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "output" / "speaker_identification_optimized"
DEFAULT_OCR_REFRESH_SECONDS = 5.0
DEFAULT_OCR_MODEL_SIZE = "medium"
OCR_MODEL_SIZES = ("medium", "small")
ANALYSIS_VERSION = 6
SUPPORTED_CHECKPOINT_VERSIONS = (ANALYSIS_VERSION,)


def _reject_caption_labels(observation):
    accepted = []
    rejected = observation.get("rejected_participant_labels", [])
    for participant in observation["participants"]:
        name = participant["name"].strip()
        if name.startswith("@"):
            rejected.append({
                "name": name,
                "reason": "caption_or_mention_prefix",
            })
        elif name.casefold().endswith(" says"):
            rejected.append({
                "name": name,
                "reason": "caption_speaker_suffix",
            })
        else:
            accepted.append(participant)
    observation["participants"] = accepted
    observation["rejected_participant_labels"] = rejected
    return observation


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Experimental webcam-off runner: keep mic checks time-aligned "
            "while reusing OCR between layout checks."
        )
    )
    parser.add_argument("--video", type=Path, default=baseline.DEFAULT_VIDEO)
    parser.add_argument(
        "--diarization", type=Path, default=baseline.DEFAULT_DIARIZATION
    )
    parser.add_argument(
        "--start", type=float, default=0.0,
        help="Window start in seconds (default: start of video).",
    )
    parser.add_argument(
        "--end", type=float, default=None,
        help="Window end in seconds (default: last video frame).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--ocr-refresh-seconds",
        type=float,
        default=DEFAULT_OCR_REFRESH_SECONDS,
        help="Maximum interval between OCR refreshes (default: 5 seconds).",
    )
    parser.add_argument(
        "--ocr-model-size",
        choices=OCR_MODEL_SIZES,
        default=DEFAULT_OCR_MODEL_SIZE,
        help="OCR model size (small is experimental; default: medium).",
    )
    return parser.parse_args(argv)


def _create_ocr(PaddleOCR, model_dir, model_size):
    if model_size == "medium":
        return baseline._create_ocr(PaddleOCR, model_dir)

    parameters = inspect.signature(PaddleOCR).parameters
    required_parameters = {
        "text_detection_model_name",
        "text_recognition_model_name",
    }
    if not required_parameters.issubset(parameters):
        raise RuntimeError(
            "The small OCR model requires PaddleOCR 3.x with configurable "
            "text detection and recognition model names."
        )

    options = {
        "text_detection_model_name": "PP-OCRv6_small_det",
        "text_recognition_model_name": "PP-OCRv6_small_rec",
    }
    if "use_textline_orientation" in parameters:
        options["use_textline_orientation"] = True
    if "use_doc_orientation_classify" in parameters:
        options["use_doc_orientation_classify"] = False
    if "use_doc_unwarping" in parameters:
        options["use_doc_unwarping"] = False
    return PaddleOCR(**options)


def _configure_ocr_device(paddle):
    requested_device = os.environ.get(
        "ZOHOMEETINGIQ_DEVICE",
        "auto",
    ).strip().lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("ZOHOMEETINGIQ_DEVICE must be auto, cpu, or cuda.")
    device_api = getattr(paddle, "device", None)
    set_device = getattr(device_api, "set_device", None)
    if requested_device == "cpu":
        if not callable(set_device):
            raise RuntimeError("PaddlePaddle cannot select the CPU device.")
        set_device("cpu")
        print("PaddleOCR is configured to use the CPU.", flush=True)
        return "cpu"
    cuda_check = getattr(device_api, "is_compiled_with_cuda", None)
    if not callable(cuda_check) or not cuda_check():
        if requested_device == "cuda":
            raise RuntimeError(
                "ZOHOMEETINGIQ_DEVICE=cuda was requested, but PaddlePaddle "
                "was installed without CUDA support."
            )
        print(
            "WARNING: PaddlePaddle is CPU-only; OCR will run on the CPU.",
            flush=True,
        )
        return "cpu"

    cuda_api = getattr(device_api, "cuda", None)
    device_count = getattr(cuda_api, "device_count", None)
    if not callable(device_count) or device_count() < 1:
        if requested_device == "cuda":
            raise RuntimeError(
                "PaddlePaddle has CUDA support, but no usable CUDA GPU was found."
            )
        if not callable(set_device):
            raise RuntimeError("PaddlePaddle cannot select the CPU device.")
        set_device("cpu")
        print(
            "WARNING: No usable PaddlePaddle CUDA device; OCR will use CPU.",
            flush=True,
        )
        return "cpu"
    if not callable(set_device):
        raise RuntimeError("PaddlePaddle cannot select a CUDA device.")
    set_device("gpu:0")
    print("PaddlePaddle CUDA detected; OCR will use GPU 0.", flush=True)
    return "cuda"


def _is_cuda_failure(error):
    message = str(error).lower()
    markers = (
        "cuda",
        "cudnn",
        "cublas",
        "gpu",
        "out of memory",
        "resource exhausted",
        "failed to allocate",
    )
    return any(marker in message for marker in markers)


def _create_ocr_with_cpu_fallback(
    PaddleOCR,
    model_size,
    paddle,
    device,
    device_mode,
):
    try:
        return _create_ocr(PaddleOCR, ROOT / "models", model_size), device
    except Exception as error:
        if (
            device != "cuda"
            or device_mode != "auto"
            or not _is_cuda_failure(error)
        ):
            raise

        print(
            "WARNING: PaddleOCR CUDA initialization failed; retrying on CPU: "
            "{}".format(error),
            flush=True,
        )
        paddle.device.set_device("cpu")
        return _create_ocr(PaddleOCR, ROOT / "models", model_size), "cpu"


def _observe_frame_with_cpu_fallback(
    cv2,
    image,
    timestamp,
    ocr,
    paddle,
    PaddleOCR,
    model_size,
    device,
    device_mode,
):
    try:
        return baseline._observe_frame(cv2, image, timestamp, ocr), ocr, device
    except Exception as error:
        if (
            device != "cuda"
            or device_mode != "auto"
            or not _is_cuda_failure(error)
        ):
            raise

        print(
            "WARNING: PaddleOCR CUDA inference failed; retrying this frame "
            "on CPU: {}".format(error),
            flush=True,
        )
        paddle.device.set_device("cpu")
        cpu_ocr = _create_ocr(PaddleOCR, ROOT / "models", model_size)
        observation = baseline._observe_frame(cv2, image, timestamp, cpu_ocr)
        return observation, cpu_ocr, "cpu"


def _label_signatures(cv2, image, participants):
    signatures = {}
    height, width = image.shape[:2]
    for participant in participants:
        x1, y1, x2, y2 = participant["label_bounds"]
        icon_left = baseline._mic_icon_bounds(
            cv2, image, participant["label_bounds"], participant["name"]
        )[0]
        left = max(0, int(math.floor(x1)))
        right = min(width, int(math.ceil(min(x2, icon_left - 2))))
        top = max(0, int(math.floor(y1)))
        bottom = min(height, int(math.ceil(y2)))
        if right <= left or bottom <= top:
            continue
        crop = image[top:bottom, left:right]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )
        signatures[(participant["name"], tuple(participant["label_bounds"]))] = mask
    return signatures


def _cached_labels_changed(cv2, image, anchor, anchor_signatures):
    current = _label_signatures(cv2, image, anchor["participants"])
    if not anchor_signatures:
        return False

    changed_count = len(current.keys() ^ anchor_signatures.keys())
    for key, signature in current.items():
        if key not in anchor_signatures:
            continue
        reference = anchor_signatures[key]
        if signature.shape != reference.shape:
            changed_count += 1
            continue
        changed_pixels = cv2.countNonZero(cv2.bitwise_xor(signature, reference))
        ink_pixels = max(
            cv2.countNonZero(signature),
            cv2.countNonZero(reference),
            1,
        )
        if changed_pixels / float(ink_pixels) >= 0.45:
            changed_count += 1

    required_changes = math.ceil(len(anchor_signatures) * 0.75)
    return changed_count >= required_changes


def _refresh_mic_observation(cv2, image, timestamp, anchor):
    height, width = image.shape[:2]
    participants = []
    for original in anchor["participants"]:
        participant = copy.deepcopy(original)
        name = participant["name"]
        bounds = participant["label_bounds"]
        state, confidence, reason = baseline._classify_mic_icon(
            cv2, image, bounds, name
        )
        participant.update({
            "mic_state": state,
            "mic_confidence": confidence,
            "mic_reason": reason,
            "mic_icon_bounds": list(
                baseline._mic_icon_bounds(cv2, image, bounds, name)
            ),
        })
        participants.append(participant)

    ocr_lines = copy.deepcopy(anchor["ocr_lines"])
    observation = {
        "timestamp": timestamp,
        "frame_size": {"width": width, "height": height},
        "participants": participants,
        "ocr_lines": ocr_lines,
        "layout_cue": baseline._detect_layout_prominence(
            cv2, image, participants, ocr_lines
        ),
        "ocr_source_timestamp": anchor["timestamp"],
        "ocr_age_seconds": round(timestamp - anchor["timestamp"], 3),
        "ocr_reused": True,
        "ocr_refresh_reason": None,
    }
    return observation


def _checkpoint_payload(
    video_path,
    refresh_seconds,
    observations,
    failures,
    ocr_model_size=DEFAULT_OCR_MODEL_SIZE,
):
    stat = video_path.stat()
    compact_observations = []
    for observation in observations.values():
        compact = dict(observation)
        if (
            compact.get("ocr_reused")
            and compact.get("ocr_source_timestamp") is not None
        ):
            compact.pop("ocr_lines", None)
        compact_observations.append(compact)
    return {
        "video": str(video_path.resolve()),
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "analysis_version": ANALYSIS_VERSION,
        "ocr_refresh_seconds": refresh_seconds,
        "ocr_model_size": ocr_model_size,
        "observations": compact_observations,
        "failed_timestamps": failures,
    }


def _write_checkpoint(path, payload):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _load_checkpoint(
    path,
    video_path,
    refresh_seconds,
    ocr_model_size=DEFAULT_OCR_MODEL_SIZE,
):
    if not path.exists():
        return {}, {}
    with path.open("r", encoding="utf-8") as file:
        checkpoint = json.load(file)
    stat = video_path.stat()
    matches = (
        checkpoint.get("video") == str(video_path.resolve())
        and checkpoint.get("video_size") == stat.st_size
        and checkpoint.get("video_mtime_ns") == stat.st_mtime_ns
        and checkpoint.get("analysis_version") in SUPPORTED_CHECKPOINT_VERSIONS
        and checkpoint.get("ocr_refresh_seconds") == refresh_seconds
        and checkpoint.get("ocr_model_size", DEFAULT_OCR_MODEL_SIZE)
        == ocr_model_size
    )
    if not matches:
        print("Optimized checkpoint does not match this input/configuration; starting fresh.")
        return {}, {}
    observation_items = checkpoint.get("observations", [])
    ocr_lines_by_timestamp = {
        round(item["timestamp"], 3): item["ocr_lines"]
        for item in observation_items
        if "ocr_lines" in item
    }
    ocr_lines_by_timestamp.update({
        round(item["timestamp"], 3): item["ocr_lines"]
        for item in checkpoint.get("ocr_anchors", [])
        if "ocr_lines" in item
    })
    observations = {
        round(item["timestamp"], 3): item
        for item in observation_items
    }
    for item in observations.values():
        if "ocr_lines" in item:
            continue
        source_timestamp = item.get("ocr_source_timestamp")
        source_key = (
            round(source_timestamp, 3)
            if source_timestamp is not None else None
        )
        if source_key not in ocr_lines_by_timestamp:
            raise RuntimeError(
                "Checkpoint is missing OCR lines for a reused observation."
            )
        item["ocr_lines"] = ocr_lines_by_timestamp[source_key]
    anchors = {
        round(item["timestamp"], 3): item
        for item in checkpoint.get("ocr_anchors", [])
    }
    return observations, anchors


def _read_frame(cv2, capture, timestamp):
    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
    success, image = capture.read()
    if not success or image is None:
        return None
    return image


def _collect_observations(
    video_path,
    timestamps,
    checkpoint_path,
    refresh_seconds,
    ocr_model_size=DEFAULT_OCR_MODEL_SIZE,
):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required. Install the webcamoff dependencies before running."
        ) from error

    observations, _ = _load_checkpoint(
        checkpoint_path, video_path, refresh_seconds, ocr_model_size
    )
    pending = [timestamp for timestamp in timestamps if timestamp not in observations]
    failures = []
    cached_count = len(timestamps) - len(pending)
    if cached_count:
        print(
            "Resuming from checkpoint: {} cached samples; {} remaining.".format(
                cached_count, len(pending)
            ),
            flush=True,
        )
    if pending:
        try:
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise RuntimeError(
                "PaddleOCR is required. Install the webcamoff dependencies "
                "before running."
            ) from error

        import paddle

        ocr_device = _configure_ocr_device(paddle)
        device_mode = os.environ.get(
            "ZOHOMEETINGIQ_DEVICE",
            "auto",
        ).strip().lower()
        ocr, ocr_device = _create_ocr_with_cpu_fallback(
            PaddleOCR,
            ocr_model_size,
            paddle,
            ocr_device,
            device_mode,
        )
    else:
        ocr = None
        ocr_device = "cpu"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open video: {}".format(video_path))

    anchor = None
    anchor_signatures = {}
    refresh_counts = {}
    frame_read_seconds = 0.0
    signature_check_seconds = 0.0
    ocr_seconds = 0.0
    mic_check_seconds = 0.0
    checkpoint_seconds = 0.0
    started = time.monotonic()
    timestamp_indices = {
        timestamp: index for index, timestamp in enumerate(timestamps)
    }
    previous_pending_index = None
    try:
        for pending_index, timestamp in enumerate(pending, start=1):
            timestamp_index = timestamp_indices[timestamp]
            if (
                previous_pending_index is None
                or timestamp_index != previous_pending_index + 1
            ):
                anchor = None
                anchor_signatures = {}
            operation_started = time.monotonic()
            image = _read_frame(cv2, capture, timestamp)
            frame_read_seconds += time.monotonic() - operation_started
            if image is None:
                failures.append(timestamp)
                previous_pending_index = timestamp_index
                continue

            refresh_reason = None
            if anchor is None:
                refresh_reason = "initial"
            elif timestamp - anchor["timestamp"] >= refresh_seconds:
                refresh_reason = "periodic_layout_check"
            else:
                operation_started = time.monotonic()
                labels_changed = _cached_labels_changed(
                    cv2, image, anchor, anchor_signatures
                )
                signature_check_seconds += time.monotonic() - operation_started
                if labels_changed:
                    refresh_reason = "participant_label_change"

            if refresh_reason is not None:
                operation_started = time.monotonic()
                observation, ocr, ocr_device = _observe_frame_with_cpu_fallback(
                    cv2,
                    image,
                    timestamp,
                    ocr,
                    paddle,
                    PaddleOCR,
                    ocr_model_size,
                    ocr_device,
                    device_mode,
                )
                ocr_seconds += time.monotonic() - operation_started
                _reject_caption_labels(observation)
                observation.update({
                    "ocr_source_timestamp": timestamp,
                    "ocr_age_seconds": 0.0,
                    "ocr_reused": False,
                    "ocr_refresh_reason": refresh_reason,
                })
                anchor = observation
                operation_started = time.monotonic()
                anchor_signatures = _label_signatures(
                    cv2, image, anchor["participants"]
                )
                signature_check_seconds += time.monotonic() - operation_started
                refresh_counts[refresh_reason] = (
                    refresh_counts.get(refresh_reason, 0) + 1
                )
            else:
                operation_started = time.monotonic()
                observation = _refresh_mic_observation(
                    cv2, image, timestamp, anchor
                )
                mic_check_seconds += time.monotonic() - operation_started

            observations[round(timestamp, 3)] = observation
            previous_pending_index = timestamp_index
            if pending_index % 25 == 0 or pending_index == len(pending):
                elapsed = time.monotonic() - started
                refresh_summary = ", ".join(
                    "{} {}".format(reason, count)
                    for reason, count in sorted(refresh_counts.items())
                ) or "none"
                print(
                    "New frames: {}/{} | cached: {} | OCR refreshes: {} "
                    "({}) | time min: read {:.1f}, OCR {:.1f}, mic {:.1f}, "
                    "signature {:.1f}, checkpoint {:.1f}, elapsed {:.1f}".format(
                        pending_index,
                        len(pending),
                        cached_count,
                        sum(refresh_counts.values()),
                        refresh_summary,
                        frame_read_seconds / 60.0,
                        ocr_seconds / 60.0,
                        mic_check_seconds / 60.0,
                        signature_check_seconds / 60.0,
                        checkpoint_seconds / 60.0,
                        elapsed / 60.0,
                    ),
                    flush=True,
                )
                operation_started = time.monotonic()
                _write_checkpoint(
                    checkpoint_path,
                    _checkpoint_payload(
                        video_path,
                        refresh_seconds,
                        observations,
                        failures,
                        ocr_model_size,
                    ),
                )
                checkpoint_seconds += time.monotonic() - operation_started
    finally:
        capture.release()
        _write_checkpoint(
            checkpoint_path,
            _checkpoint_payload(
                video_path,
                refresh_seconds,
                observations,
                failures,
                ocr_model_size,
            ),
        )

    if failures:
        raise RuntimeError(
            "Could not decode {} sampled video frame(s); first failures: {}".format(
                len(failures), failures[:10]
            )
        )
    return [
        _reject_caption_labels(observations[timestamp])
        for timestamp in timestamps
    ]


def run(args):
    if not args.video.is_file():
        raise FileNotFoundError("Video not found: {}".format(args.video))
    if not args.diarization.is_file():
        raise FileNotFoundError("Diarization JSON not found: {}".format(args.diarization))
    if (
        not math.isfinite(args.start)
        or args.start < 0
        or not math.isfinite(args.ocr_refresh_seconds)
        or args.ocr_refresh_seconds <= 0
        or args.ocr_model_size not in OCR_MODEL_SIZES
    ):
        raise ValueError(
            "Require --start >= 0, --ocr-refresh-seconds > 0, and a supported "
            "--ocr-model-size."
        )

    window_end = (
        args.end
        if args.end is not None
        else baseline._video_last_frame_timestamp(args.video)
    )
    if not math.isfinite(window_end) or window_end <= args.start:
        raise ValueError("Require --start < --end.")

    segments = baseline._load_segments(
        args.diarization, args.start, window_end
    )
    timestamps = baseline._sample_times(segments, args.start, window_end)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "frame_observations_checkpoint.json"
    observations = _collect_observations(
        args.video,
        timestamps,
        checkpoint_path,
        args.ocr_refresh_seconds,
        args.ocr_model_size,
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
        "window": {"start": args.start, "end": window_end},
        "sampling_interval_seconds": baseline.SAMPLE_INTERVAL,
        "ocr_refresh_interval_seconds": args.ocr_refresh_seconds,
        "ocr_model_size": args.ocr_model_size,
        "ocr_confidence_threshold": baseline.OCR_CONFIDENCE_THRESHOLD,
        "ocr_frames": sum(not item["ocr_reused"] for item in observations),
        "mic_observations": len(observations),
        "rejected_participant_labels": [
            {
                "timestamp": observation["timestamp"],
                **rejected,
            }
            for observation in observations
            for rejected in observation.get("rejected_participant_labels", [])
        ],
        "observations": observations,
        "layout_changes": layout_changes,
        "name_resolution": name_diagnostics,
        "resolution": resolution_diagnostics,
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Segments:", len(output))
    print("Mic observations:", len(observations))
    print("OCR frames:", diagnostics["ocr_frames"])
    print("Window: {:.3f}-{:.3f}s".format(args.start, window_end))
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
