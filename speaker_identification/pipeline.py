from __future__ import annotations

import ctypes
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

from .audio_video_matcher import match_turns_to_tracks
from .confirmations import load_identity_confirmations
from .device_manager import component_device_report, inspect_torch_device
from .identity_resolver import resolve_identities
from .layout_classifier import ZohoLayoutClassifier
from .mouth_motion_analyzer import mouth_motion_score
from .participant_detector import ParticipantDetector
from .participant_ocr import ParticipantOCR
from .participant_ocr import stable_label_tile_ids
from .participant_tracker import ParticipantTracker
from .participant_ui_detector import ParticipantUIDetector
from .schemas import (
    identified_transcript,
    speaker_turn_transcript,
    transcript_sha256,
    transcript_speaker_ids,
    transcript_turns,
)
from .speaker_ui_matcher import (
    discover_participant_names,
    match_turns_to_ui_speakers,
)
from .video_sync import iter_extract_frames, probe_media

LOGGER = logging.getLogger(__name__)
MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _peak_working_set_bytes() -> int | None:
    if os.name == "nt":
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(MemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            return int(counters.PeakWorkingSetSize)
        return None

    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if os.name == "nt" else value * 1024
    except (ImportError, OSError, AttributeError):
        return None


def _model_path() -> Path:
    configured = os.getenv("ZOHOMEETINGIQ_YUNET_MODEL")
    if configured:
        return Path(configured).expanduser().resolve()
    cache_root = Path(
        os.getenv(
            "ZOHOMEETINGIQ_IDENTITY_MODEL_DIR",
            str(Path.home() / ".cache" / "zohomeetingiq" / "speaker_identity"),
        )
    ).expanduser()
    return cache_root / MODEL_FILENAME


def _selected_turns(
    turns: list[dict[str, Any]],
    maximum_turns: int,
) -> list[dict[str, Any]]:
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for turn in turns:
        speaker_id = str(turn.get("speaker_id") or "UNKNOWN")
        by_speaker.setdefault(speaker_id, []).append(turn)

    for speaker_turns in by_speaker.values():
        speaker_turns.sort(key=lambda turn: float(turn.get("start", 0)))

    if maximum_turns <= 0 or not by_speaker:
        return []
    speaker_ids = sorted(by_speaker)
    base_limit, extra_slots = divmod(maximum_turns, len(speaker_ids))
    limits = {
        speaker_id: min(
            base_limit + int(speaker_index < extra_slots),
            len(by_speaker[speaker_id]),
        )
        for speaker_index, speaker_id in enumerate(speaker_ids)
    }
    remaining = max(0, maximum_turns - sum(limits.values()))
    while remaining:
        progressed = False
        for speaker_id in speaker_ids:
            if limits[speaker_id] >= len(by_speaker[speaker_id]):
                continue
            limits[speaker_id] += 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break

    selected = []
    for speaker_id in speaker_ids:
        speaker_turns = by_speaker[speaker_id]
        limit = limits[speaker_id]
        if limit == 0:
            continue
        if limit == len(speaker_turns):
            selected.extend(speaker_turns)
            continue
        indices = {
            round(index * (len(speaker_turns) - 1) / max(limit - 1, 1))
            for index in range(limit)
        }
        selected.extend(
            turn
            for index, turn in enumerate(speaker_turns)
            if index in indices
        )
    return sorted(selected, key=lambda turn: float(turn.get("start", 0)))


def _sampling_times(
    turns: list[dict[str, Any]],
    duration_seconds: float,
    maximum_turns: int,
    frames_per_second: float,
    maximum_window_seconds: float,
    sampling_interval_seconds: float | None = None,
    transition_window_seconds: float = 0.75,
) -> list[float]:
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be positive.")
    if sampling_interval_seconds is not None and sampling_interval_seconds <= 0:
        raise ValueError("sampling_interval_seconds must be positive.")
    if maximum_window_seconds < 0 or transition_window_seconds < 0:
        raise ValueError("Sampling windows must be non-negative.")

    interval = (
        float(sampling_interval_seconds)
        if sampling_interval_seconds is not None
        else 1.0 / float(frames_per_second)
    )
    transition_window = min(
        float(transition_window_seconds),
        float(maximum_window_seconds) / 2.0,
    )
    selected_turns = _selected_turns(turns, maximum_turns)
    if not selected_turns:
        if duration_seconds <= 0:
            return []
        return [
            duration_seconds * portion
            for portion in (0.15, 0.5, 0.85)
        ]

    samples = set()
    for turn in selected_turns:
        start = max(0.0, float(turn.get("start", 0)))
        end = max(start, float(turn.get("end", start)))
        if duration_seconds > 0:
            end = min(end, duration_seconds)
        turn_duration = end - start
        samples.update(
            round(value, 3)
            for value in (start, (start + end) / 2.0, end)
        )
        if turn_duration <= 0 or transition_window <= 0:
            continue

        dense_interval = interval / 2.0
        for boundary in (start, end):
            lower = max(0.0, boundary - transition_window)
            upper = (
                min(duration_seconds, boundary + transition_window)
                if duration_seconds > 0
                else boundary + transition_window
            )
            samples.add(round(boundary, 3))
            count = int((upper - lower) / dense_interval)
            samples.update(
                round(lower + index * dense_interval, 3)
                for index in range(count + 1)
            )
            samples.add(round(upper, 3))

    ordered = sorted(
        value for value in samples
        if value >= 0 and (duration_seconds <= 0 or value <= duration_seconds)
    )
    minimum_separation = min(0.1, interval / 4.0)
    deduplicated = []
    for timestamp in ordered:
        if (
            deduplicated
            and timestamp - deduplicated[-1] < minimum_separation
        ):
            continue
        deduplicated.append(timestamp)
    return deduplicated


def _iter_unique_decoded_frames(
    frames: Iterable[dict[str, Any]],
    skipped: list[dict[str, Any]],
    minimum_separation_seconds: float = 0.05,
) -> Iterable[dict[str, Any]]:
    seen_timestamps: set[float] = set()
    previous_timestamp: float | None = None
    previous_frame: Any = None
    for sampled in frames:
        timestamp = round(float(sampled["timestamp"]), 6)
        requested = round(
            float(sampled.get("requested_timestamp", timestamp)),
            3,
        )
        frame = sampled["frame"]
        reason = None
        if timestamp in seen_timestamps:
            reason = "same_decoded_video_timestamp"
        elif (
            previous_timestamp is not None
            and 0 <= timestamp - previous_timestamp < minimum_separation_seconds
            and previous_frame is not None
            and frame.shape == previous_frame.shape
            and (frame == previous_frame).all()
        ):
            reason = "identical_nearby_frame"

        if reason:
            skipped.append({
                "requested_timestamp": requested,
                "decoded_timestamp": timestamp,
                "reason": reason,
            })
            continue

        seen_timestamps.add(timestamp)
        previous_timestamp = timestamp
        previous_frame = frame
        yield sampled


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def run_identity_pipeline(
    recording_id: str,
    video_path: Path,
    transcript_path: Path,
    output_dir: Path | None = None,
    first_party_mapping: dict[str, dict[str, Any]] | None = None,
    human_confirmations: dict[str, dict[str, Any]] | None = None,
    maximum_turns: int = 120,
    frames_per_second: float = 1.0,
    maximum_window_seconds: float = 3.0,
    sampling_interval_seconds: float | None = None,
    transition_window_seconds: float = 0.75,
) -> dict[str, Any]:
    """Create additive identity sidecars without mutating the source transcript."""
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be positive.")
    if sampling_interval_seconds is not None and sampling_interval_seconds <= 0:
        raise ValueError("sampling_interval_seconds must be positive.")
    if transition_window_seconds < 0:
        raise ValueError("transition_window_seconds must be non-negative.")
    effective_transition_window_seconds = min(
        float(transition_window_seconds),
        float(maximum_window_seconds) / 2.0,
    )
    video_path = Path(video_path)
    transcript_path = Path(transcript_path)
    if output_dir is None:
        output_dir = transcript_path.parent.parent / "speaker_identification"
    output_dir = Path(output_dir)

    if not transcript_path.is_file():
        raise FileNotFoundError(f"Canonical transcript is missing: {transcript_path}")
    source_hash = transcript_sha256(transcript_path)
    with transcript_path.open("r", encoding="utf-8") as handle:
        transcript = json.load(handle)
    if not isinstance(transcript, dict):
        raise ValueError("Canonical transcript must be a JSON object.")

    turns = transcript_turns(transcript)
    speaker_ids = transcript_speaker_ids(transcript, turns)
    confirmation_path = output_dir / "identity_confirmations.json"
    if human_confirmations is None:
        human_confirmations = load_identity_confirmations(
            confirmation_path,
            recording_id,
            turns,
        )
    device_report = inspect_torch_device()
    LOGGER.info(
        "Speaker identity optional PyTorch device selected: %s",
        device_report.selected_torch_device,
    )
    print(
        "[IDENTITY][DEVICE] "
        f"PyTorch={device_report.selected_torch_device}; "
        "PyAV=cpu; OpenCV=cpu; Tesseract=cpu",
        flush=True,
    )
    LOGGER.info(
        "Speaker identity non-PyTorch components run on CPU: PyAV, OpenCV, Tesseract."
    )

    started = time.perf_counter()
    errors = []
    media_timing = None
    detector = None
    ocr = None
    ui_detector = None
    layout_classifier = None
    visual_observations = []
    frame_observations = []
    motion_observations = []
    label_observations = []
    participant_ui_observations = []
    active_tile_observations = []
    layout_observations = []
    rejected_active_indicator_candidates = []
    zoom_name_cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    zoom_name_strip_ocr_runs = 0
    decoded_frame_count = 0

    try:
        media_timing = probe_media(video_path)
    except Exception as exc:
        errors.append(f"media_probe: {type(exc).__name__}: {exc}")
        LOGGER.exception("Could not inspect media timing for %s.", video_path)

    timing_data = media_timing.to_dict() if media_timing else None
    video_duration = (
        media_timing.video.duration_seconds
        if media_timing and media_timing.video
        else 0.0
    ) or 0.0
    sample_times = _sampling_times(
        turns,
        video_duration,
        maximum_turns,
        frames_per_second,
        maximum_window_seconds,
        sampling_interval_seconds,
        effective_transition_window_seconds,
    )
    audio_sample_times = list(sample_times)
    selected_turns = _selected_turns(turns, maximum_turns)
    selected_turn_ids = {
        str(turn.get("turn_id") or "")
        for turn in selected_turns
    }
    skipped_turns = [
        {
            "turn_id": str(turn.get("turn_id") or ""),
            "start": float(turn.get("start", 0.0)),
            "end": float(turn.get("end", turn.get("start", 0.0))),
            "reason": "maximum_turn_sampling_budget",
        }
        for turn in turns
        if str(turn.get("turn_id") or "") not in selected_turn_ids
    ]
    if media_timing and media_timing.audio_video_offset_seconds is not None:
        sample_times = sorted({
            min(
                max(
                    0.0,
                    timestamp - media_timing.audio_video_offset_seconds,
                ),
                video_duration,
            )
            for timestamp in sample_times
        })
    video_sample_times = list(sample_times)
    planned_sample_count = len(video_sample_times)
    progress_step = max(1, (planned_sample_count + 99) // 100)
    next_progress_sample = progress_step
    reported_progress_sample = 0
    frame_processing_started = time.perf_counter()
    print(
        "[IDENTITY][PLAN] "
        f"{len(selected_turns):,}/{len(turns):,} diarized turns selected; "
        f"{planned_sample_count:,} video frame samples scheduled "
        f"across {video_duration / 60.0:.1f} minutes of video.",
        flush=True,
    )

    model_path = _model_path()
    try:
        detector = ParticipantDetector(model_path)
    except Exception as exc:
        errors.append(f"face_detector: {type(exc).__name__}: {exc}")
        LOGGER.exception("YuNet face detector is unavailable.")

    try:
        ocr = ParticipantOCR()
    except Exception as exc:
        errors.append(f"participant_ocr: {type(exc).__name__}: {exc}")
        LOGGER.exception("Tesseract participant OCR is unavailable.")

    if ocr:
        try:
            layout_classifier = ZohoLayoutClassifier()
        except Exception as exc:
            errors.append(f"layout_classifier: {type(exc).__name__}: {exc}")
            LOGGER.exception("Zoho layout classification is unavailable.")
        try:
            ui_detector = ParticipantUIDetector()
        except Exception as exc:
            errors.append(f"participant_ui_detector: {type(exc).__name__}: {exc}")
            LOGGER.exception("Zoho participant UI detection is unavailable.")

    duplicate_frame_targets: list[dict[str, Any]] = []
    decoded_target_times: set[float] = set()
    frames = _iter_unique_decoded_frames(
        iter_extract_frames(video_path, video_sample_times),
        duplicate_frame_targets,
        minimum_separation_seconds=min(
            0.05,
            (sampling_interval_seconds or 1.0 / max(frames_per_second, 0.01))
            / 4.0,
        ),
    )

    tracker = ParticipantTracker()
    previous_by_track: dict[str, dict[str, Any]] = {}

    def report_frame_progress(
        processed_samples: int,
        current_timestamp: float | None,
        force: bool = False,
    ) -> None:
        nonlocal next_progress_sample, reported_progress_sample
        processed_samples = min(processed_samples, planned_sample_count)
        if not planned_sample_count:
            return
        if processed_samples <= reported_progress_sample and not force:
            return
        if processed_samples < next_progress_sample and not force:
            return

        elapsed = time.perf_counter() - frame_processing_started
        progress = processed_samples / planned_sample_count
        remaining_samples = planned_sample_count - processed_samples
        if processed_samples and remaining_samples:
            eta_seconds = elapsed * remaining_samples / processed_samples
            eta = f"~{eta_seconds / 60.0:.1f} min remaining"
        elif remaining_samples:
            eta = "estimating remaining time"
        else:
            eta = "complete"
        video_position = (
            f"; video position {current_timestamp:.1f}/"
            f"{video_duration:.1f}s"
            if current_timestamp is not None
            else ""
        )
        print(
            "[IDENTITY][PROGRESS] "
            f"{progress:.0%} ({processed_samples:,}/{planned_sample_count:,} "
            f"samples; {decoded_frame_count:,} frames analyzed; "
            f"{len(duplicate_frame_targets):,} duplicates skipped)"
            f"{video_position}; elapsed {elapsed / 60.0:.1f} min; {eta}.",
            flush=True,
        )
        reported_progress_sample = processed_samples
        next_progress_sample = processed_samples + progress_step

    for sampled in frames:
        frame = sampled["frame"]
        timestamp = float(sampled["timestamp"])
        decoded_target_times.add(round(
            float(sampled.get("requested_timestamp", timestamp)),
            3,
        ))
        decoded_frame_count += 1
        detections = []
        if detector:
            try:
                detections = detector.detect(frame)
            except Exception as exc:
                errors.append(f"face_detection_frame: {type(exc).__name__}: {exc}")
                LOGGER.exception("Face detection failed at %.3f seconds.", timestamp)

        height, width = frame.shape[:2]
        frame_observations.append({
            "timestamp": round(timestamp, 3),
            "requested_timestamp": round(
                float(sampled.get("requested_timestamp", timestamp)),
                3,
            ),
            "frame_width": width,
            "frame_height": height,
            "faces_detected": len(detections),
            "face_detector_available": detector is not None,
        })
        tracked_faces = tracker.update(
            timestamp,
            detections,
            (width, height),
        )
        current_tracks = set()
        for face in tracked_faces:
            track_id = str(face["track_id"])
            current_tracks.add(track_id)
            previous = previous_by_track.get(track_id)
            if previous and 0 < timestamp - previous["timestamp"] <= 1.0:
                try:
                    motion = mouth_motion_score(
                        previous["frame"],
                        frame,
                        previous["face"],
                        face,
                        timestamp - previous["timestamp"],
                    )
                except Exception as exc:
                    motion = {
                        "available": False,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                    errors.append(f"mouth_motion: {type(exc).__name__}: {exc}")
                if motion.get("available"):
                    motion_observations.append({
                        "track_id": track_id,
                        "timestamp": (timestamp + previous["timestamp"]) / 2,
                        **motion,
                    })
            previous_by_track[track_id] = {
                "frame": frame,
                "face": face,
                "timestamp": timestamp,
            }
            visual_observations.append({
                "evidence_id": f"VIS_{len(visual_observations) + 1:06d}",
                "timestamp": timestamp,
                "track_id": track_id,
                "participant_tile_id": track_id,
                "bbox": [round(float(value), 2) for value in face["bbox"]],
                "face_detection_score": round(float(face["score"]), 4),
                "landmarks": face.get("landmarks", []),
                "device": detector.device if detector else "unavailable",
            })

        for track_id in list(previous_by_track):
            if track_id not in current_tracks:
                if timestamp - previous_by_track[track_id]["timestamp"] > 1.0:
                    previous_by_track.pop(track_id, None)

        labels = []
        if ocr:
            try:
                zoom_borders = (
                    ui_detector.detect_zoom_borders(frame)
                    if ui_detector
                    else []
                )
                raw_labels = []
                if zoom_borders:
                    for border in zoom_borders:
                        border_key = tuple(int(value) for value in border)
                        cached = zoom_name_cache.get(border_key)
                        if (
                            cached is not None
                            and timestamp - float(cached["timestamp"]) < 5.0
                        ):
                            name = str(cached["name"])
                            confidence = float(cached["confidence"])
                        else:
                            strip_observations = ocr.read_name_strips(
                                frame,
                                timestamp,
                                [border],
                            )
                            zoom_name_strip_ocr_runs += 1
                            if strip_observations:
                                strip = strip_observations[0]
                                name = str(strip["candidate_name"])
                                confidence = float(strip["ocr_confidence"])
                            else:
                                name = ""
                                confidence = 0.0
                            zoom_name_cache[border_key] = {
                                "name": name,
                                "confidence": confidence,
                                "timestamp": timestamp,
                            }
                        if name:
                            x, y, width, height = border_key
                            raw_labels.append({
                                "candidate_name": name,
                                "ocr_text": name,
                                "ocr_confidence": confidence,
                                "bbox": [
                                    x,
                                    y + int(height * 0.58),
                                    width,
                                    height - int(height * 0.58),
                                ],
                                "timestamp": timestamp,
                                "layout_type": "zoom_gallery",
                                "evidence_source": "video_ocr_name_strip",
                            })
                else:
                    raw_labels = ocr.read_labels(frame, timestamp)
                layout = layout_classifier.classify(
                    frame,
                    raw_labels,
                    tracked_faces,
                )
                labels = layout["labels"]
            except Exception as exc:
                errors.append(f"ocr_frame: {type(exc).__name__}: {exc}")
                LOGGER.exception("Participant OCR failed at %.3f seconds.", timestamp)
                labels = []
                layout = {
                    "layout_type": "unknown",
                    "layout_reason": (
                        f"Layout classification failed: {type(exc).__name__}."
                    ),
                    "regions": [],
                    "participant_name_candidates": [],
                }
            for item in labels:
                item["evidence_id"] = (
                    f"OCR_{len(label_observations) + 1:06d}"
                )
                label_observations.append(item)
            layout_observations.append({
                "timestamp": round(timestamp, 3),
                "layout_type": layout["layout_type"],
                "layout_reason": layout["layout_reason"],
                "regions": layout["regions"],
                "participant_name_candidate_count": len(
                    layout["participant_name_candidates"]
                ),
            })
            frame_observations[-1].update({
                "layout_type": layout["layout_type"],
                "participant_name_candidate_count": len(
                    layout["participant_name_candidates"]
                ),
            })

        if ui_detector:
            try:
                tile_observations, active_tile = ui_detector.observe(
                    frame,
                    timestamp,
                    labels,
                )
                participant_ui_observations.extend(tile_observations)
                active_tile_observations.append(active_tile)
                rejected_active_indicator_candidates.extend(
                    active_tile.get(
                        "rejected_active_indicator_candidates",
                        [],
                    )
                )
            except Exception as exc:
                errors.append(
                    f"participant_ui_frame: {type(exc).__name__}: {exc}"
                )
                LOGGER.exception(
                    "Zoho participant UI detection failed at %.3f seconds.",
                    timestamp,
                )

        report_frame_progress(
            decoded_frame_count + len(duplicate_frame_targets),
            timestamp,
        )

    final_processed_samples = min(
        planned_sample_count,
        decoded_frame_count + len(duplicate_frame_targets),
    )
    if (
        final_processed_samples != reported_progress_sample
        or (planned_sample_count > 0 and reported_progress_sample == 0)
    ):
        report_frame_progress(
            final_processed_samples,
            timestamp if decoded_frame_count else None,
            force=True,
        )
    print(
        "[IDENTITY][POST] Frame analysis finished; resolving speaker identities "
        "and writing evidence files.",
        flush=True,
    )

    track_aliases = stable_label_tile_ids(label_observations)
    for observation in visual_observations:
        observation["participant_tile_id"] = track_aliases.get(
            observation["track_id"],
            observation["track_id"],
        )
    for observation in label_observations:
        track_id = observation.get("track_id")
        observation["participant_tile_id"] = (
            track_aliases.get(str(track_id), str(track_id))
            if track_id
            else observation.get("participant_tile_id")
        )
        observation["candidate_label_track_id"] = (
            observation["participant_tile_id"]
            if observation.get("participant_name_candidate")
            else None
        )
    for observation in participant_ui_observations:
        tile_id = observation.get("participant_tile_id")
        observation["participant_tile_id"] = (
            track_aliases.get(str(tile_id), str(tile_id))
            if tile_id
            else None
        )
        observation["candidate_label_track_id"] = (
            observation["participant_tile_id"]
        )
    for observation in active_tile_observations:
        tile_id = observation.get("participant_tile_id")
        observation["participant_tile_id"] = (
            track_aliases.get(str(tile_id), str(tile_id))
            if tile_id
            else None
        )
        observation["candidate_label_track_id"] = (
            observation.get("participant_tile_id")
        )
    for observation in motion_observations:
        observation["track_id"] = track_aliases.get(
            observation["track_id"],
            observation["track_id"],
        )

    offset = None
    if media_timing and media_timing.synchronization_reliable:
        offset = media_timing.audio_video_offset_seconds
    turn_matches, speaker_track_candidates = match_turns_to_tracks(
        turns,
        motion_observations,
        offset,
    )
    turn_ui_matches, speaker_ui_candidates = match_turns_to_ui_speakers(
        turns,
        active_tile_observations,
        offset,
    )
    discovered_participant_names = discover_participant_names(
        participant_ui_observations,
    )
    for item in turn_ui_matches:
        if item.get("status") != "VERIFIED":
            continue
        speaker_candidate = speaker_ui_candidates.get(
            str(item.get("speaker_id") or ""),
            {},
        )
        if (
            speaker_candidate.get("identity_status") != "VERIFIED"
            or speaker_candidate.get("candidate_name") != item.get("candidate_name")
        ):
            item["status"] = "UNVERIFIED"
            item["participant_name"] = None
            item["reason"] = (
                "The active-speaker indicator matched this turn, but the "
                "speaker ID is not verified across distinct speaking turns."
            )
    speaker_map = resolve_identities(
        recording_id,
        speaker_ids,
        label_observations,
        speaker_track_candidates,
        first_party_mapping=first_party_mapping,
        human_confirmations=human_confirmations,
        speaker_ui_candidates=speaker_ui_candidates,
    )
    speaker_map["source_transcript_sha256"] = source_hash

    identified = identified_transcript(
        transcript,
        speaker_map,
        {
            str(item["turn_id"]): item
            for item in turn_ui_matches
            if item.get("turn_id")
        },
    )
    status_by_speaker = {
        speaker_id: entry["identity_status"]
        for speaker_id, entry in speaker_map["speakers"].items()
    }
    for item in turn_matches:
        item["identity_status"] = status_by_speaker.get(
            item.get("speaker_id"),
            "UNKNOWN",
        )

    elapsed = time.perf_counter() - started
    offset = (
        media_timing.audio_video_offset_seconds
        if media_timing and media_timing.audio_video_offset_seconds is not None
        else 0.0
    )
    sampling_intervals = []
    sampled_turn_ids = set()
    for turn in selected_turns:
        turn_id = str(turn.get("turn_id") or "")
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        audio_decoded_samples = sorted({
            round(timestamp + offset, 3)
            for timestamp in decoded_target_times
            if start <= timestamp + offset <= end
        })
        mapped_targets = [
            round(timestamp - offset, 3)
            for timestamp in audio_sample_times
            if start - effective_transition_window_seconds
            <= timestamp
            <= end + effective_transition_window_seconds
        ]
        decoded_targets = [
            timestamp
            for timestamp in mapped_targets
            if timestamp in decoded_target_times
        ]
        if audio_decoded_samples:
            sampled_turn_ids.add(turn_id)
        gap_bounds = [start, *audio_decoded_samples, end]
        unsampled_gaps = [
            [left, right]
            for left, right in zip(gap_bounds, gap_bounds[1:])
            if right > left
        ]
        sampling_intervals.append({
            "turn_id": turn_id,
            "audio_start": start,
            "audio_end": end,
            "overlap": bool(turn.get("overlap", False)),
            "sampled_audio_timestamps": audio_decoded_samples,
            "requested_sample_count": len(mapped_targets),
            "decoded_sample_count": len(audio_decoded_samples),
            "transition_context_sample_count": max(
                0,
                len(decoded_targets) - len(audio_decoded_samples),
            ),
            "status": (
                "sampled" if audio_decoded_samples else "no_frame_decoded"
            ),
            "gaps_between_sample_instants_seconds": unsampled_gaps,
        })
    unmatched_sample_times = [
        round(timestamp, 3)
        for timestamp in video_sample_times
        if round(timestamp, 3) not in decoded_target_times
    ]
    sampling_report = {
        "strategy": (
            "Diarized interval start, midpoint, and end, with denser samples "
            "around interval boundaries."
        ),
        "configured_sampling_interval_seconds": (
            float(sampling_interval_seconds)
            if sampling_interval_seconds is not None
            else 1.0 / float(frames_per_second)
        ),
        "transition_window_seconds": effective_transition_window_seconds,
        "transition_sampling_interval_seconds": (
            float(sampling_interval_seconds)
            if sampling_interval_seconds is not None
            else 1.0 / float(frames_per_second)
        ) / 2.0,
        "time_basis": "video presentation timestamps; audio targets adjusted by measured offset when available",
        "requested_sample_count": len(video_sample_times),
        "unique_decoded_frame_count": decoded_frame_count,
        "duplicate_frame_targets_skipped": duplicate_frame_targets,
        "requested_targets_without_decoded_frame": unmatched_sample_times,
        "selected_turn_count": len(selected_turns),
        "sampled_turn_count": len(sampled_turn_ids),
        "selected_turn_ids": sorted(selected_turn_ids),
        "skipped_turns": skipped_turns,
        "skipped_intervals": [
            {
                "turn_id": item["turn_id"],
                "start": item["audio_start"],
                "end": item["audio_end"],
                "reason": "no_frame_decoded",
            }
            for item in sampling_intervals
            if item["status"] == "no_frame_decoded"
        ] + [
            {
                "turn_id": item["turn_id"],
                "start": item["start"],
                "end": item["end"],
                "reason": item["reason"],
            }
            for item in skipped_turns
        ],
        "turn_intervals": sampling_intervals,
        "continuous_coverage": False,
        "coverage_note": (
            "Only listed frame timestamps were inspected. Gaps between samples "
            "and unselected turn intervals were not continuously analyzed."
        ),
    }
    identity_evidence = {
        "schema_version": 1,
        "recording_id": recording_id,
        "source_transcript_sha256": source_hash,
        "media_timing": timing_data,
        "models": {
            "face_detector": (
                detector.model_name if detector else "UNAVAILABLE"
            ),
            "face_landmarks": "YuNet 5-point localization only",
            "mouth_motion": "OpenCV Farneback optical flow (candidate-only)",
            "active_speaker_model": (
                "Participant-tile-gated green activity indicator plus "
                "region-qualified display-name OCR"
                if ui_detector
                else "UNAVAILABLE"
            ),
            "ocr": "Tesseract 5" if ocr else "UNAVAILABLE",
        },
        "devices": {
            **component_device_report(device_report.selected_torch_device),
            "face_detector": detector.device if detector else "unavailable",
            "mouth_motion": "cpu",
            "ocr": ocr.device if ocr else "unavailable",
            "participant_ui_detector": "cpu" if ui_detector else "unavailable",
        },
        "video_observations": visual_observations,
        "frame_observations": frame_observations,
        "layout_observations": layout_observations,
        "label_observations": label_observations,
        "participant_ui_observations": participant_ui_observations,
        "active_tile_observations": active_tile_observations,
        "discovered_participant_names": discovered_participant_names,
        "rejected_active_indicator_candidates": (
            rejected_active_indicator_candidates
        ),
        "sampling": sampling_report,
        "mouth_motion_observations": motion_observations,
        "turn_evidence": turn_matches,
        "turn_ui_evidence": turn_ui_matches,
        "speaker_ui_candidates": speaker_ui_candidates,
        "human_confirmation_evidence": {
            speaker_id: list(mapping.get("evidence_ids", []))
            for speaker_id, mapping in human_confirmations.items()
        },
        "speaker_track_candidates": speaker_track_candidates,
        "processing": {
            "frames_requested": len(sample_times),
            "frames_decoded": decoded_frame_count,
            "face_observations": len(visual_observations),
            "ocr_observations": len(label_observations),
            "zoom_name_strip_ocr_runs": zoom_name_strip_ocr_runs,
            "zoom_name_cache_entries": len(zoom_name_cache),
            "participant_name_candidate_observations": sum(
                item.get("participant_name_candidate") is True
                for item in label_observations
            ),
            "layout_unknown_frames": sum(
                item.get("layout_type") == "unknown"
                for item in layout_observations
            ),
            "participant_ui_observations": len(participant_ui_observations),
            "discovered_participant_names": len(discovered_participant_names),
            "active_tile_observations": sum(
                item.get("status") == "CANDIDATE"
                for item in active_tile_observations
            ),
            "active_speaker_indicator_observations": sum(
                item.get("active_speaker_indicator_verified") is True
                for item in participant_ui_observations
            ),
            "rejected_active_indicator_candidates": len(
                rejected_active_indicator_candidates
            ),
            "unique_unmuted_mic_observations": sum(
                item.get("unique_unmuted_mic_candidate") is True
                for item in active_tile_observations
            ),
            "motion_observations": len(motion_observations),
            "elapsed_seconds": round(elapsed, 3),
            "peak_process_working_set_bytes": _peak_working_set_bytes(),
            "peak_gpu_allocated_bytes": device_report.probe_peak_allocated_bytes,
            "errors": errors,
            "identity_verification_policy": (
                "Microphone and camera state are diagnostic only. OCR labels "
                "are candidates only inside recognized participant UI "
                "regions. Active indicators must be inside or enclose an "
                "associated participant tile. A UI-derived speaker name "
                "requires matching meeting active-speaker indicators in at "
                "least two distinct, "
                "non-overlapping diarized turns with reliable audio/video "
                "synchronization. This rule is conservative and has not been "
                "calibrated against a manually labeled accuracy set."
            ),
        },
    }
    speaker_map["identity_status_counts"] = {
        status: sum(
            1 for entry in speaker_map["speakers"].values()
            if entry["identity_status"] == status
        )
        for status in ("VERIFIED", "UNVERIFIED", "UNKNOWN")
    }

    evidence_path = output_dir / "identity_evidence.json"
    map_path = output_dir / "speaker_map.json"
    identified_path = output_dir / "identified_transcript.json"
    speaker_turns_path = output_dir / "speaker_turns.json"
    speaker_turns = speaker_turn_transcript(identified, source_hash)
    _write_json_atomic(evidence_path, identity_evidence)
    _write_json_atomic(map_path, speaker_map)
    _write_json_atomic(identified_path, identified)
    _write_json_atomic(speaker_turns_path, speaker_turns)

    resulting_hash = transcript_sha256(transcript_path)
    if resulting_hash != source_hash:
        raise RuntimeError(
            "Canonical transcript integrity check failed after identity processing."
        )

    return {
        "recording_id": recording_id,
        "speaker_map_path": str(map_path),
        "identity_evidence_path": str(evidence_path),
        "identified_transcript_path": str(identified_path),
        "speaker_turns_path": str(speaker_turns_path),
        "source_transcript_sha256": source_hash,
        "identity_status_counts": speaker_map["identity_status_counts"],
        "frames_decoded": decoded_frame_count,
        "elapsed_seconds": round(elapsed, 3),
        "torch_device": device_report.selected_torch_device,
        "face_detector_device": detector.device if detector else "unavailable",
        "ocr_device": ocr.device if ocr else "unavailable",
        "human_confirmations_path": (
            str(confirmation_path) if confirmation_path.is_file() else None
        ),
        "human_confirmed_speakers": len(human_confirmations),
        "errors": errors,
        "synchronization_reliable": (
            media_timing.synchronization_reliable if media_timing else False
        ),
    }
