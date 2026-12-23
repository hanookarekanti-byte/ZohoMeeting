import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Callable

if __package__:
    from .video_utils import video_duration_seconds as _video_duration_seconds
else:
    from video_utils import video_duration_seconds as _video_duration_seconds


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TALKNETUSE_DIR = PROJECT_ROOT / "TalkNetUse"
TALKNET_EVIDENCE_SCRIPT = SCRIPT_DIR / "talknet_evidence.py"
_VENV_BIN = "Scripts" if os.name == "nt" else "bin"
_PYTHON = "python.exe" if os.name == "nt" else "python"
PIPELINE_PYTHON = Path(
    os.environ.get(
        "ZOHOMEETINGIQ_TALKNET_PYTHON",
        str(PROJECT_ROOT / ".venv-talknet" / _VENV_BIN / _PYTHON),
    )
).expanduser().resolve()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _segments_from_diarization(data) -> list[dict]:
    segments = data.get("turns") if isinstance(data, dict) else data
    if not isinstance(segments, list) or not segments:
        raise ValueError("Diarization must contain a non-empty turns list.")
    output = []
    for index, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise ValueError("Diarization turn {} must be an object.".format(index))
        missing = {"start", "end", "speaker_id", "text"} - set(segment)
        if missing:
            raise ValueError(
                "Diarization turn {} is missing {}.".format(
                    index,
                    ", ".join(sorted(missing)),
                )
            )
        start = float(segment["start"])
        end = float(segment["end"])
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
            or not isinstance(segment["text"], str)
        ):
            raise ValueError("Diarization turn {} has invalid data.".format(index))
        output.append({
            "start": start,
            "end": end,
            "speaker_id": str(segment["speaker_id"]),
            "text": segment["text"],
        })
    return output


def _valid_name(value) -> str | None:
    if not isinstance(value, str):
        return None
    name = " ".join(value.split()).strip()
    if (
        not name
        or name.casefold() in {"unknown", "none", "null"}
        or name.casefold().startswith("tile_")
        or name.endswith(("...", "…", "..", "-"))
    ):
        return None
    return name


def _valid_name_list(values) -> list[str]:
    if not isinstance(values, list):
        values = [values]
    names = []
    for value in values:
        name = _valid_name(value)
        if name and name not in names:
            names.append(name)
    return names


def _same_turn(first: dict, second: dict) -> bool:
    timestamps_match = (
        abs(float(first["start"]) - float(second["start"])) <= 0.001
        and abs(float(first["end"]) - float(second["end"])) <= 0.001
    )
    texts_match = (
        "text" not in first
        or "text" not in second
        or first["text"] == second["text"]
    )
    speakers_match = (
        "speaker_id" not in first
        or "speaker_id" not in second
        or str(first["speaker_id"]) == str(second["speaker_id"])
    )
    return timestamps_match and texts_match and speakers_match


def _named_segment_names(segment: dict) -> list[str]:
    return _valid_name_list(segment.get("speaker_name"))


def _named_segment_name(segment: dict) -> str | None:
    names = _named_segment_names(segment)
    return names[0] if len(names) == 1 else None


def _webcamoff_mapping_evidence(
    diarization_data,
    webcamoff_segments,
    turn_indices=None,
    reliability_diagnostics=None,
):
    turns = _segments_from_diarization(diarization_data)
    if not isinstance(webcamoff_segments, list):
        raise ValueError("Webcam-off output must contain a segment list.")
    selected_indices = (
        list(range(len(turns))) if turn_indices is None else list(turn_indices)
    )
    if len(webcamoff_segments) != len(selected_indices):
        raise ValueError(
            "Webcam-off output must contain one entry per selected turn."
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

    selected_turns = [turns[index] for index in selected_indices]
    reliable_speaker_names = None
    reliable_turn_candidates = None
    if reliability_diagnostics is not None:
        reliable_turn_candidates = _webcamoff_diagnostic_candidates(
            selected_turns, reliability_diagnostics
        )
        reliable_speaker_names = _reliable_webcamoff_speaker_names(
            selected_turns,
            reliability_diagnostics,
            reliable_turn_candidates,
        )

    mapped_turns = {}
    speaker_names: dict[str, dict[str, int]] = {}
    for index, (turn, segment) in enumerate(
        zip(selected_turns, webcamoff_segments),
        start=1,
    ):
        if not isinstance(segment, dict) or not _same_turn(turn, segment):
            raise ValueError(
                "Webcam-off segment {} does not match diarization.".format(index)
            )
        speaker_id = str(turn["speaker_id"])
        candidate_names = _named_segment_names(segment)
        if reliable_turn_candidates is not None:
            if len(candidate_names) == 1:
                if (
                    reliable_speaker_names.get(speaker_id)
                    != candidate_names[0]
                ):
                    candidate_names = []
            else:
                eligible = set(
                    reliable_turn_candidates[index - 1]["eligible_candidates"]
                )
                candidate_names = [
                    name for name in candidate_names if name in eligible
                ]
        candidate_name = (
            candidate_names[0] if len(candidate_names) == 1 else None
        )
        if candidate_name:
            speaker_counts = speaker_names.setdefault(speaker_id, {})
            speaker_counts[candidate_name] = (
                speaker_counts.get(candidate_name, 0) + 1
            )
        mapped_turns[selected_indices[index - 1]] = {
            "speaker_id": speaker_id,
            "start": turn["start"],
            "end": turn["end"],
            "candidate_name": candidate_name,
            "candidate_names": candidate_names,
            "method": "webcam_off_mic" if candidate_names else None,
            "webcamoff_analyzed": True,
        }

    speakers = {}
    for speaker_id, names in speaker_names.items():
        if len(names) != 1:
            continue
        name, support_count = next(iter(names.items()))
        speakers[speaker_id] = {
            "speaker_name": name,
            "status": (
                "REPEATED_TURN_EVIDENCE"
                if support_count >= 2
                else "SINGLE_TURN_EVIDENCE"
            ),
            "supporting_turn_count": support_count,
        }

    mapping_turns = [
        mapped_turns.get(index, {
            "speaker_id": turn["speaker_id"],
            "start": turn["start"],
            "end": turn["end"],
            "candidate_name": None,
            "candidate_names": [],
            "method": None,
            "webcamoff_analyzed": False,
        })
        for index, turn in enumerate(turns)
    ]
    return {"speakers": speakers, "turns": mapping_turns}


def _webcamoff_diagnostic_candidates(turns, diagnostics):
    if not isinstance(diagnostics, dict):
        raise ValueError("Webcam-off diagnostics must be an object.")
    resolution = diagnostics.get("resolution")
    diagnostic_turns = (
        resolution.get("turns") if isinstance(resolution, dict) else None
    )
    if not isinstance(diagnostic_turns, list) or len(diagnostic_turns) != len(turns):
        raise ValueError(
            "Webcam-off diagnostics must contain one resolution entry per turn."
        )

    diagnostic_candidates = []
    for index, (turn, diagnostic) in enumerate(zip(turns, diagnostic_turns), 1):
        if not isinstance(diagnostic, dict):
            raise ValueError(
                "Webcam-off resolution entry {} must be an object.".format(index)
            )
        if (
            str(diagnostic.get("speaker_id")) != turn["speaker_id"]
            or abs(float(diagnostic.get("start", -1)) - turn["start"]) > 0.001
            or abs(float(diagnostic.get("end", -1)) - turn["end"]) > 0.001
        ):
            raise ValueError(
                "Webcam-off resolution entry {} does not match diarization.".format(
                    index
                )
            )
        candidates = diagnostic.get("unmuted_candidates", [])
        counts = diagnostic.get("candidate_observation_counts", {})
        observation_times = diagnostic.get("observation_times", [])
        conflicts = diagnostic.get("conflicting_mic_state_names", [])
        muted = diagnostic.get("confidently_muted_names", [])
        muted_names = set(_valid_name_list(muted))
        eligible_candidates = []
        valid_candidates = _valid_name_list(candidates)
        if (
            isinstance(candidates, list)
            and isinstance(counts, dict)
            and isinstance(observation_times, list)
            and isinstance(conflicts, list)
        ):
            minimum_support = (
                max(2, math.ceil(len(observation_times) * 0.5))
                if len(candidates) == 1
                else 2
            )
            conflicting_names = set(_valid_name_list(conflicts))
            for name in valid_candidates:
                support = counts.get(name, 0)
                if (
                    isinstance(support, int)
                    and not isinstance(support, bool)
                    and support >= minimum_support
                    and name not in conflicting_names
                    and name not in muted_names
                ):
                    eligible_candidates.append(name)
        diagnostic_candidates.append({
            "candidate_count": (
                len(candidates) if isinstance(candidates, list) else 0
            ),
            "eligible_candidates": eligible_candidates,
            "muted_names": muted_names,
        })

    return diagnostic_candidates


def _reliable_webcamoff_speaker_names(
    turns,
    diagnostics,
    diagnostic_candidates=None,
):
    if diagnostic_candidates is None:
        diagnostic_candidates = _webcamoff_diagnostic_candidates(
            turns, diagnostics
        )

    confident_names: dict[str, set[str]] = defaultdict(set)
    muted_names: dict[str, set[str]] = defaultdict(set)
    for turn, diagnostic in zip(turns, diagnostic_candidates):
        speaker_id = turn["speaker_id"]
        muted_names[speaker_id].update(diagnostic["muted_names"])
        if (
            diagnostic["candidate_count"] == 1
            and len(diagnostic["eligible_candidates"]) == 1
        ):
            confident_names[speaker_id].update(
                diagnostic["eligible_candidates"]
            )

    return {
        speaker_id: next(iter(names))
        for speaker_id, names in confident_names.items()
        if len(names) == 1
        and next(iter(names)) not in muted_names.get(speaker_id, set())
    }


def merge_identity_evidence(
    diarization_data,
    talknet_evidence,
    hybrid_mapping_evidence,
) -> list[dict]:
    turns = _segments_from_diarization(diarization_data)
    if not isinstance(talknet_evidence, dict):
        raise ValueError("TalkNet identity evidence must be an object.")
    if not isinstance(hybrid_mapping_evidence, dict):
        raise ValueError("Hybrid speaker mapping evidence must be an object.")
    mapping_turns = hybrid_mapping_evidence.get("turns")
    if not isinstance(mapping_turns, list) or len(mapping_turns) != len(turns):
        raise ValueError(
            "Hybrid mapping evidence must contain one entry per diarization turn."
        )
    talknet_turns = talknet_evidence.get("turns", [])
    if not isinstance(talknet_turns, list) or len(talknet_turns) != len(turns):
        raise ValueError(
            "TalkNet evidence must contain one entry per diarization turn."
        )
    if any(not isinstance(segment, dict) for segment in mapping_turns):
        raise ValueError("Hybrid mapping turns must be objects.")
    if any(not isinstance(segment, dict) for segment in talknet_turns):
        raise ValueError("TalkNet evidence turns must be objects.")

    speaker_name_mapping = talknet_evidence.get("speaker_name_mapping", {})
    if not isinstance(speaker_name_mapping, dict):
        raise ValueError("TalkNet speaker_name_mapping must be an object.")
    talknet_speakers = {
        str(speaker_id): name
        for speaker_id, value in speaker_name_mapping.items()
        if (name := _valid_name(value))
    }
    track_name_mapping = talknet_evidence.get("track_name_mapping", {})
    if not isinstance(track_name_mapping, dict):
        raise ValueError("TalkNet track_name_mapping must be an object.")
    track_name_confidence = talknet_evidence.get(
        "track_name_confidence_mapping",
        {},
    )
    if not isinstance(track_name_confidence, dict):
        raise ValueError("TalkNet track_name_confidence_mapping must be an object.")
    associated_names: dict[str, set[str]] = defaultdict(set)
    per_turn_track_names = []
    for turn, evidence in zip(turns, talknet_turns):
        selected_track_id = evidence.get("selected_track_id")
        name_track_id = evidence.get("name_track_id")
        track_name = None
        if (
            selected_track_id is not None
            and name_track_id is not None
            and str(selected_track_id) == str(name_track_id)
        ):
            track_id = str(name_track_id)
            confidence_evidence = track_name_confidence.get(track_id, {})
            try:
                confidence = float(
                    confidence_evidence.get("best_confidence", 0.0)
                )
            except (AttributeError, TypeError, ValueError):
                confidence = 0.0
            if (
                isinstance(confidence_evidence, dict)
                and math.isfinite(confidence)
                and confidence >= 0.9
                and confidence_evidence.get("name") == track_name_mapping.get(track_id)
            ):
                track_name = _valid_name(track_name_mapping.get(track_id))
                if track_name:
                    associated_names[turn["speaker_id"]].add(track_name)
        per_turn_track_names.append(track_name)
    for speaker_id, names in associated_names.items():
        if speaker_id not in talknet_speakers and len(names) == 1:
            talknet_speakers[speaker_id] = next(iter(names))
    for index, turn in enumerate(turns):
        speaker_id = turn["speaker_id"]
        if (
            speaker_id not in talknet_speakers
            and len(associated_names.get(speaker_id, set())) != 1
        ):
            per_turn_track_names[index] = None

    hybrid_speakers = hybrid_mapping_evidence.get("speakers", {})
    if not isinstance(hybrid_speakers, dict):
        raise ValueError("Hybrid speaker mapping must be an object.")
    hybrid_speaker_names = {}
    for speaker_id, evidence in hybrid_speakers.items():
        if not isinstance(evidence, dict):
            raise ValueError("Hybrid speaker evidence entries must be objects.")
        support_count = evidence.get("supporting_turn_count", 0)
        if (
            evidence.get("status") == "REPEATED_TURN_EVIDENCE"
            and isinstance(support_count, int)
            and not isinstance(support_count, bool)
            and support_count >= 2
        ):
            name = _valid_name(evidence.get("speaker_name"))
            if name:
                hybrid_speaker_names[str(speaker_id)] = name

    output = []
    for index, (turn, talknet_turn, mapping_turn, track_name) in enumerate(
        zip(turns, talknet_turns, mapping_turns, per_turn_track_names)
    ):
        speaker_id = turn["speaker_id"]
        if (
            str(talknet_turn.get("speaker_id")) != speaker_id
            or str(mapping_turn.get("speaker_id")) != speaker_id
            or abs(float(talknet_turn["start"]) - turn["start"]) > 0.001
            or abs(float(talknet_turn["end"]) - turn["end"]) > 0.001
        ):
            raise ValueError(
                "Identity evidence turn {} does not match diarization.".format(
                    index + 1
                )
            )
        talknet_name = (
            talknet_speakers.get(speaker_id)
            or _valid_name(talknet_turn.get("speaker_name"))
            or track_name
        )
        webcamoff_candidates = _valid_name_list(
            mapping_turn.get("candidate_names", [])
        )
        if not webcamoff_candidates and mapping_turn.get("method") == "webcam_off_mic":
            candidate_name = _valid_name(mapping_turn.get("candidate_name"))
            if candidate_name:
                webcamoff_candidates = [candidate_name]
        webcamoff_name = hybrid_speaker_names.get(speaker_id)
        if talknet_name:
            resolved_names = [talknet_name]
        elif webcamoff_candidates:
            resolved_names = webcamoff_candidates
        elif webcamoff_name:
            resolved_names = [webcamoff_name]
        elif mapping_turn.get("webcamoff_analyzed"):
            resolved_names = []
        else:
            resolved_names = ["Unknown"]
        output.append({
            "start": turn["start"],
            "end": turn["end"],
            "speaker_name": resolved_names,
            "text": turn["text"],
        })
    return output


def unresolved_turn_indices(diarization_data, named_segments) -> list[int]:
    turns = _segments_from_diarization(diarization_data)
    if not isinstance(named_segments, list) or len(named_segments) != len(turns):
        raise ValueError(
            "Named output must contain one entry per diarization turn."
        )
    unresolved = []
    for index, (turn, segment) in enumerate(zip(turns, named_segments)):
        if not isinstance(segment, dict) or not _same_turn(turn, segment):
            raise ValueError(
                "Named output turn {} does not match diarization.".format(
                    index + 1
                )
            )
        if not _named_segment_name(segment):
            unresolved.append(index)
    return unresolved


def finalize_names(
    video_path: Path,
    output_dir: Path,
    duration_seconds: float | None = None,
    output_callback: Callable[[str], None] | None = None,
) -> Path:
    video_path = video_path.resolve()
    output_dir = output_dir.resolve()
    diarization_path = output_dir / "diarization.json"
    if not video_path.is_file():
        raise FileNotFoundError("Video file not found: {}".format(video_path))
    if not diarization_path.is_file():
        raise FileNotFoundError("Diarization JSON not found: {}".format(diarization_path))
    if not PIPELINE_PYTHON.is_file():
        raise FileNotFoundError(
            "TalkNet Python environment not found: {}".format(PIPELINE_PYTHON)
        )
    if not TALKNETUSE_DIR.is_dir():
        raise FileNotFoundError("TalkNetUse source folder not found.")
    diarization_data = _read_json(diarization_path)
    _segments_from_diarization(diarization_data)
    video_duration = _video_duration_seconds(video_path)
    end_seconds = min(
        duration_seconds if duration_seconds is not None else video_duration,
        video_duration,
    )
    if end_seconds <= 0:
        raise ValueError("The requested evidence interval is empty.")

    evidence_dir = output_dir / "identity_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    talknet_evidence_path = evidence_dir / "talknet_speaker_identity_evidence.json"
    command = [
        str(PIPELINE_PYTHON),
        "-B",
        str(TALKNET_EVIDENCE_SCRIPT),
        "--talknetuse-dir",
        str(TALKNETUSE_DIR),
        "--video",
        str(video_path),
        "--diarization",
        str(diarization_path),
        "--output-dir",
        str(evidence_dir),
        "--start",
        "0",
        "--end",
        str(end_seconds),
    ]
    if output_callback is None:
        subprocess.run(command, cwd=SCRIPT_DIR, check=True)
    else:
        process = subprocess.Popen(
            command,
            cwd=SCRIPT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("TalkNet subprocess output stream was not created.")
        with process.stdout:
            for line in process.stdout:
                output_callback(line)
        return_code = process.wait()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)
    return finalize_from_evidence(output_dir)


def finalize_from_evidence(
    output_dir: Path,
    webcamoff_segments=None,
    webcamoff_turn_indices=None,
    reliability_diagnostics=None,
) -> Path:
    output_dir = output_dir.resolve()
    diarization_path = output_dir / "diarization.json"
    named_path = output_dir / "diarization_named.json"
    evidence_dir = output_dir / "identity_evidence"
    talknet_evidence_path = evidence_dir / "talknet_speaker_identity_evidence.json"
    for path in (diarization_path, talknet_evidence_path):
        if not path.is_file():
            raise FileNotFoundError("Required identity evidence not found: {}".format(path))
    diarization_data = _read_json(diarization_path)
    _segments_from_diarization(diarization_data)
    if webcamoff_segments is None:
        webcamoff_segments = []
        webcamoff_turn_indices = []
    mapping_evidence = _webcamoff_mapping_evidence(
        diarization_data,
        webcamoff_segments,
        turn_indices=webcamoff_turn_indices,
        reliability_diagnostics=reliability_diagnostics,
    )
    mapping_evidence_path = evidence_dir / "webcamoff_mapping_evidence.json"
    mapping_evidence_path.write_text(
        json.dumps(mapping_evidence, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    final_segments = merge_identity_evidence(
        diarization_data,
        _read_json(talknet_evidence_path),
        mapping_evidence,
    )
    named_path.write_text(
        json.dumps(final_segments, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Final JSON:", named_path)
    return named_path
