import json
import math
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import config
from extract_participant_names import normalize_name_text


MIN_TRACK_OBSERVATIONS = 3
MIN_ACTIVE_SCORE = 0.0
MIN_SCORE_MARGIN = 0.1
MIN_SPEAKER_CONSENSUS_SCORE = 0.3
MIN_SPEAKER_CONSENSUS_RATIO = 2.0


def _associate_names(talknet_frames, ocr_samples):
    name_scores = defaultdict(lambda: defaultdict(float))
    if not talknet_frames:
        return {}

    for sample in ocr_samples:
        for detection in sample.get("detections", []):
            text = normalize_name_text(detection.get("text", ""))
            track_id = detection.get("track_id")
            if not text or track_id is None:
                continue

            confidence = float(detection.get("confidence", 0.0))
            name_scores[str(track_id)][text] += confidence

    return {
        track_id: max(scores, key=scores.get)
        for track_id, scores in name_scores.items()
        if scores
    }


def segment_track_evidence(segments, talknet_frames):
    evidence = []
    for segment_index, segment in enumerate(segments):
        start = float(segment["start"])
        end = float(segment["end"])
        frame_scores = defaultdict(list)

        for frame in talknet_frames:
            timestamp = float(frame["timestamp_seconds"])
            if start <= timestamp <= end:
                for face in frame.get("faces", []):
                    frame_scores[str(face["track_id"])].append(
                        float(face["raw_score"])
                    )

        ranked_tracks = sorted(
            (
                (
                    sum(scores) / len(scores),
                    len(scores),
                    track_id,
                )
                for track_id, scores in frame_scores.items()
            ),
            reverse=True,
        )
        eligible_tracks = [
            item
            for item in ranked_tracks
            if item[1] >= MIN_TRACK_OBSERVATIONS
        ]
        best = eligible_tracks[0] if eligible_tracks else None
        runner_up = eligible_tracks[1] if len(eligible_tracks) > 1 else None
        margin = (
            best[0] - runner_up[0]
            if best is not None and runner_up is not None
            else None
        )
        accepted = (
            best is not None
            and best[0] > MIN_ACTIVE_SCORE
            and (margin is None or margin >= MIN_SCORE_MARGIN)
        )

        evidence.append({
            "segment_index": segment_index,
            "speaker_id": segment.get("speaker_id"),
            "start": segment["start"],
            "end": segment["end"],
            "best_track_id": best[2] if best is not None else None,
            "best_mean_score": (
                round(best[0], 3) if best is not None else None
            ),
            "best_observation_count": best[1] if best is not None else 0,
            "candidate_track_ids": [
                item[2] for item in eligible_tracks[:3]
            ],
            "runner_up_track_id": (
                runner_up[2] if runner_up is not None else None
            ),
            "runner_up_mean_score": (
                round(runner_up[0], 3) if runner_up is not None else None
            ),
            "score_margin": round(margin, 3) if margin is not None else None,
            "selected_track_id": best[2] if accepted else None,
        })

    return evidence


def speaker_track_candidates(segments, talknet_frames):
    return {
        track_id
        for evidence in segment_track_evidence(segments, talknet_frames)
        for track_id in evidence["candidate_track_ids"]
    }


def segment_track_ocr_targets(segments, talknet_frames):
    targets = defaultdict(set)
    for evidence in segment_track_evidence(segments, talknet_frames):
        track_id = evidence["best_track_id"]
        if track_id is None:
            continue

        start = float(evidence["start"])
        end = float(evidence["end"])
        best_observation = None
        for frame in talknet_frames:
            timestamp = float(frame["timestamp_seconds"])
            if not start <= timestamp <= end:
                continue
            for face in frame.get("faces", []):
                if str(face["track_id"]) != track_id:
                    continue
                score = float(face["raw_score"])
                if (
                    best_observation is None
                    or score > best_observation[0]
                ):
                    best_observation = (score, timestamp)

        if best_observation is not None:
            targets[round(best_observation[1], 3)].add(track_id)

    return dict(targets)


def speaker_track_mapping(segments, talknet_frames):
    weights = defaultdict(lambda: defaultdict(float))
    support_counts = defaultdict(Counter)
    for evidence in segment_track_evidence(segments, talknet_frames):
        speaker_id = evidence["speaker_id"]
        track_id = evidence["selected_track_id"]
        score = evidence["best_mean_score"]
        if (
            speaker_id is None
            or track_id is None
            or score is None
            or score < MIN_SPEAKER_CONSENSUS_SCORE
        ):
            continue

        margin = evidence["score_margin"]
        margin_weight = min(max(margin or 0.25, 0.25), 1.5)
        observation_weight = math.log1p(
            evidence["best_observation_count"]
        )
        weights[str(speaker_id)][track_id] += (
            score * margin_weight * observation_weight
        )
        support_counts[str(speaker_id)][track_id] += 1

    mapping = {}
    for speaker_id, track_weights in weights.items():
        ranked_tracks = sorted(
            track_weights,
            key=lambda track_id: (
                support_counts[speaker_id][track_id],
                track_weights[track_id],
            ),
            reverse=True,
        )
        if (
            len(ranked_tracks) == 1
            or support_counts[speaker_id][ranked_tracks[0]]
            > support_counts[speaker_id][ranked_tracks[1]]
            or track_weights[ranked_tracks[0]]
            >= track_weights[ranked_tracks[1]]
            * MIN_SPEAKER_CONSENSUS_RATIO
        ):
            mapping[speaker_id] = ranked_tracks[0]

    return mapping


def _match_known_name(name, known_names):
    candidates = [
        candidate
        for candidate in known_names
        if len(candidate) > len(name)
        and candidate.casefold() != name.casefold()
    ]
    if not candidates:
        return name

    best_match = max(
        candidates,
        key=lambda candidate: SequenceMatcher(
            None,
            name.casefold(),
            candidate.casefold(),
        ).ratio(),
    )
    similarity = SequenceMatcher(
        None,
        name.casefold(),
        best_match.casefold(),
    ).ratio()
    return best_match if similarity >= 0.78 else name


def _segment_ocr_name(evidence, ocr_samples, known_names=()):
    candidate_ids = evidence["candidate_track_ids"]
    if not candidate_ids:
        return None, None

    start = float(evidence["start"])
    end = float(evidence["end"])
    names_by_track = defaultdict(Counter)
    for sample in ocr_samples:
        timestamp = float(sample.get("timestamp_seconds", -1))
        if not start <= timestamp <= end:
            continue
        for detection in sample.get("detections", []):
            track_id = str(detection.get("track_id"))
            if track_id not in candidate_ids:
                continue
            text = normalize_name_text(detection.get("text", ""))
            if not text:
                continue
            try:
                confidence = float(detection.get("confidence", 0.0))
            except (TypeError, ValueError):
                continue
            names_by_track[track_id][text] += confidence

    for track_id in candidate_ids:
        if names_by_track.get(track_id):
            name_votes = names_by_track[track_id]
            name = max(name_votes, key=name_votes.get)
            return _match_known_name(name, known_names), track_id
    return None, None


def _speaker_name_consensus(segments, evidence, segment_names):
    name_weights = defaultdict(lambda: defaultdict(float))
    support_counts = defaultdict(Counter)
    for segment, item, name in zip(segments, evidence, segment_names):
        speaker_id = segment.get("speaker_id")
        score = item["best_mean_score"]
        track_id = item["selected_track_id"]
        if (
            speaker_id is None
            or name is None
            or track_id is None
            or score is None
            or score < MIN_SPEAKER_CONSENSUS_SCORE
        ):
            continue

        margin = item["score_margin"]
        margin_weight = min(max(margin or 0.25, 0.25), 1.5)
        observation_weight = math.log1p(item["best_observation_count"])
        name_weights[str(speaker_id)][name] += (
            score * margin_weight * observation_weight
        )
        support_counts[str(speaker_id)][name] += 1

    mapping = {}
    for speaker_id, weights in name_weights.items():
        ranked_names = sorted(
            weights,
            key=lambda name: (
                support_counts[speaker_id][name],
                weights[name],
            ),
            reverse=True,
        )
        if (
            len(ranked_names) == 1
            or support_counts[speaker_id][ranked_names[0]]
            > support_counts[speaker_id][ranked_names[1]]
            or weights[ranked_names[0]]
            >= weights[ranked_names[1]]
            * MIN_SPEAKER_CONSENSUS_RATIO
        ):
            mapping[speaker_id] = ranked_names[0]

    return mapping


def _resolve_segment_name(evidence, segment_name, name_track_id, speaker_name):
    if speaker_name is not None:
        return speaker_name, "speaker_consensus"
    if segment_name is not None:
        return segment_name, "segment_ocr"
    return "UNKNOWN", "unknown"


def build_final_transcript(segments, talknet_report, ocr_samples):
    talknet_frames = talknet_report["frames"]
    track_names = _associate_names(talknet_frames, ocr_samples)
    known_names = set(track_names.values())
    speaker_tracks = speaker_track_mapping(segments, talknet_frames)
    segment_evidence = segment_track_evidence(segments, talknet_frames)
    segment_names = [
        _segment_ocr_name(item, ocr_samples, known_names)
        for item in segment_evidence
    ]
    speaker_names = _speaker_name_consensus(
        segments,
        segment_evidence,
        [
            name
            if item["selected_track_id"] == name_track_id
            else None
            for item, (name, name_track_id) in zip(
                segment_evidence,
                segment_names,
            )
        ],
    )

    transcript = []
    for segment, item, (segment_name, name_track_id) in zip(
        segments,
        segment_evidence,
        segment_names,
    ):
        speaker_id = segment.get("speaker_id")
        speaker_name, _ = _resolve_segment_name(
            item,
            segment_name,
            name_track_id,
            speaker_names.get(str(speaker_id))
            if speaker_id is not None
            else None,
        )
        transcript.append({
            "start": segment["start"],
            "end": segment["end"],
            "speaker_name": speaker_name,
            "text": segment["text"],
        })

    return transcript, speaker_tracks, track_names


def write_final_transcript(
    selected_segments_path,
    talknet_report_path,
    participant_names_path,
):
    selected_segments_path = Path(selected_segments_path)
    talknet_report_path = Path(talknet_report_path)
    participant_names_path = Path(participant_names_path)

    for path in (
        selected_segments_path,
        talknet_report_path,
        participant_names_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required pipeline input not found: {path}")

    with open(selected_segments_path, "r", encoding="utf-8-sig") as file:
        segments = json.load(file)
    with open(talknet_report_path, "r", encoding="utf-8-sig") as file:
        talknet_report = json.load(file)
    with open(participant_names_path, "r", encoding="utf-8-sig") as file:
        ocr_samples = json.load(file)

    transcript, speaker_tracks, track_names = build_final_transcript(
        segments,
        talknet_report,
        ocr_samples,
    )
    segment_evidence = segment_track_evidence(
        segments,
        talknet_report["frames"],
    )
    for evidence in segment_evidence:
        speaker_id = evidence["speaker_id"]
        evidence["speaker_consensus_track_id"] = (
            speaker_tracks.get(str(speaker_id))
            if speaker_id is not None
            else None
        )
    segment_names = [
        _segment_ocr_name(item, ocr_samples, track_names.values())
        for item in segment_evidence
    ]
    speaker_names = _speaker_name_consensus(
        segments,
        segment_evidence,
        [
            name
            if item["selected_track_id"] == name_track_id
            else None
            for item, (name, name_track_id) in zip(
                segment_evidence,
                segment_names,
            )
        ],
    )
    for evidence, (segment_name, name_track_id) in zip(
        segment_evidence,
        segment_names,
    ):
        speaker_id = evidence["speaker_id"]
        consensus_name = (
            speaker_names.get(str(speaker_id))
            if speaker_id is not None
            else None
        )
        evidence["segment_ocr_name"] = segment_name
        evidence["segment_name_track_id"] = name_track_id
        evidence["speaker_consensus_name"] = consensus_name
        resolved_name, name_source = _resolve_segment_name(
            evidence,
            segment_name,
            name_track_id,
            consensus_name,
        )
        evidence["speaker_name_source"] = name_source
        evidence["final_speaker_name"] = resolved_name

    output_path = config.OUTPUT_DIR / "predictions" / "final_transcript.json"
    report_path = (
        config.REPORT_DIR / "final_transcript_report.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(transcript, file, indent=2, ensure_ascii=False)
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump({
            "status": "completed",
            "segment_count": len(transcript),
            "speaker_name_policy": (
                "per_segment_talknet_with_whisperx_speaker_consensus"
            ),
            "speaker_track_mapping": speaker_tracks,
            "speaker_name_mapping": speaker_names,
            "segment_track_evidence": segment_evidence,
            "track_name_mapping": track_names,
            "unknown_name_count": sum(
                item["speaker_name"] == "UNKNOWN"
                for item in transcript
            ),
            "final_transcript_path": str(output_path),
        }, file, indent=2, ensure_ascii=False)

    return output_path, report_path
