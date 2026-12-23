import json
import tempfile
import unittest
from pathlib import Path

from diarization.run_webcam_off_names import (
    _load_confirmed_speaker_names,
    apply_voice_identity,
    build_named_segments,
    normalize_transcript,
    rank_talknet_visual_candidates,
    select_transcript_interval,
)
from diarization.voice_identity import VoiceProfileStore
from main import project_named_segments


def tile_interval(
    start,
    end,
    *,
    mic_on,
    highlight=False,
    camera_on=False,
    confidence=0.95,
    camera_confidence=0.95,
    mic_icon_score=None,
    camera_icon_score=None,
):
    return {
        "start": start,
        "end": end,
        "mic_on": mic_on,
        "camera_on": camera_on,
        "camera_confidence": camera_confidence,
        "camera_icon_score": (
            camera_icon_score
            if camera_icon_score is not None
            else (0.1 if camera_on else 0.95)
        ),
        "mic_icon_score": (
            mic_icon_score
            if mic_icon_score is not None
            else (0.1 if mic_on else 0.95)
        ),
        "highlight_border": highlight,
        "validated": True,
        "name_unresolved": False,
        "confidence": confidence,
    }


def stable_low_confidence_mic_interval(start, end):
    record = tile_interval(
        start,
        end,
        mic_on=True,
        confidence=0.632,
        camera_confidence=0.832,
        mic_icon_score=0.3679,
        camera_icon_score=0.8317,
    )
    record["mic_icon_agreement"] = 1.0
    record["mic_icon_samples"] = 3
    record["camera_state_conflict"] = True
    return record


def talknet_turn():
    return {
        "turn_id": "TURN_1",
        "speaker_id": "SPEAKER_00",
        "start": 0.0,
        "end": 1.0,
        "text": "spoken words",
        "words": [{
            "text": "spoken words",
            "start": 0.0,
            "end": 1.0,
            "speaker_id": "SPEAKER_00",
        }],
    }


def talknet_frames(score_pairs):
    frames = []
    for index, pair in enumerate(score_pairs):
        faces = []
        for item in pair:
            if isinstance(item, dict):
                faces.append(item)
            else:
                track_id, score = item
                faces.append({
                    "track_id": track_id,
                    "raw_score": score,
                    "speaking": score >= 0,
                    "x1": 10 if track_id == 1 else 120,
                    "y1": 10,
                    "x2": 30 if track_id == 1 else 140,
                    "y2": 30,
                })
        frames.append({
            "frame_number": index,
            "timestamp_seconds": index / 10.0,
            "faces": faces,
        })
    return {
        "video": "meeting.mp4",
        "source_fps": 10.0,
        "face_detection_stride": 1,
        "frames": frames,
    }


def named_track_intervals():
    intervals = []
    tile_labels = []
    for frame_index in range(10):
        timestamp = frame_index / 10.0
        end = round(min(timestamp + 0.1, 1.0), 3)
        for track_id, name, tile_index, tile_box in (
            (
                1,
                "Alice Example",
                0,
                {"x1": 0, "y1": 0, "x2": 100, "y2": 100},
            ),
            (
                2,
                "Bob Example",
                1,
                {"x1": 100, "y1": 0, "x2": 200, "y2": 100},
            ),
        ):
            tile_label_index = len(tile_labels)
            tile_labels.append({
                "tile_index": tile_index,
                "tile_box": tile_box,
                "timestamp_seconds": timestamp,
                "speaker_name": name,
                "ocr_confidence": 0.95,
            })
            intervals.append({
                "speaker_name": name,
                "track_id": track_id,
                "start": timestamp,
                "end": end,
                "tile_index": tile_index,
                "tile_label_index": tile_label_index,
                "tile_box": tile_box,
                "tile_observed_at_seconds": timestamp,
                "identity_confidence": 0.95,
            })
    return {
        "speaker_intervals": intervals,
        "tile_labels": tile_labels,
    }


def live_camera_timeline(*, motion_camera_on=True):
    return {
        "tiles": {
            name: [{
                "start": 0.0,
                "end": 1.0,
                "camera_on": True,
                "motion_camera_on": motion_camera_on,
                "camera_state_conflict": False,
                "camera_confidence": 0.95,
                "validated": True,
                "name_unresolved": False,
            }]
            for name in ("Alice Example", "Bob Example")
        },
    }


class WebcamOffSpeakerMappingTests(unittest.TestCase):
    def test_talknet_ranks_positive_face_scores_and_preserves_track_tile_evidence(self):
        prediction_data = talknet_frames([
            [(1, 1.2), (2, 0.4)]
            for _ in range(10)
        ])

        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            named_track_intervals(),
            prediction_data,
        )

        self.assertTrue(evidence["confident"])
        self.assertEqual(
            evidence["ranked_names"],
            ["Alice Example", "Bob Example"],
        )
        self.assertEqual(evidence["speaker_name"], "Alice Example")
        self.assertEqual(
            evidence["frame_evidence"][0]["faces"],
            [
                {
                    "track_id": 1,
                    "raw_score": 1.2,
                    "speaking": True,
                    "positive_candidate": True,
                    "face_box": {
                        "x1": 10.0,
                        "y1": 10.0,
                        "x2": 30.0,
                        "y2": 30.0,
                    },
                    "participant_name": "Alice Example",
                    "tile_index": 0,
                    "tile_label_index": 0,
                    "tile_box": {
                        "x1": 0,
                        "y1": 0,
                        "x2": 100,
                        "y2": 100,
                    },
                    "tile_observed_at_seconds": 0.0,
                    "identity_confidence": 0.95,
                    "gallery_layout_verified": False,
                    "mapping_status": "mapped",
                },
                {
                    "track_id": 2,
                    "raw_score": 0.4,
                    "speaking": True,
                    "positive_candidate": True,
                    "face_box": {
                        "x1": 120.0,
                        "y1": 10.0,
                        "x2": 140.0,
                        "y2": 30.0,
                    },
                    "participant_name": "Bob Example",
                    "tile_index": 1,
                    "tile_label_index": 1,
                    "tile_box": {
                        "x1": 100,
                        "y1": 0,
                        "x2": 200,
                        "y2": 100,
                    },
                    "tile_observed_at_seconds": 0.0,
                    "identity_confidence": 0.95,
                    "gallery_layout_verified": False,
                    "mapping_status": "mapped",
                },
            ],
        )

    def test_consumes_exact_track_tile_observations_when_available(self):
        prediction_data = talknet_frames([
            [(1, 1.2), (2, 0.4)]
            for _ in range(10)
        ])
        timestamps = {
            "speaker_intervals": [],
            "track_tile_observations": [],
        }
        for frame in prediction_data["frames"]:
            timestamp = frame["timestamp_seconds"]
            for face in frame["faces"]:
                is_alice = face["track_id"] == 1
                timestamps["track_tile_observations"].append({
                    "frame_number": frame["frame_number"],
                    "timestamp_seconds": timestamp,
                    "track_id": face["track_id"],
                    "raw_score": face["raw_score"],
                    "speaking": face["speaking"],
                    "face_box": {
                        key: face[key]
                        for key in ("x1", "y1", "x2", "y2")
                    },
                    "speaker_name": (
                        "Alice Example" if is_alice else "Bob Example"
                    ),
                    "tile_index": 0 if is_alice else 1,
                    "tile_box": (
                        {"x1": 0, "y1": 0, "x2": 100, "y2": 100}
                        if is_alice
                        else {"x1": 100, "y1": 0, "x2": 200, "y2": 100}
                    ),
                    "ocr_confidence": 0.95,
                    "mapping_status": "mapped",
                })

        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            prediction_data,
        )

        self.assertTrue(evidence["confident"])
        self.assertEqual(
            evidence["ranked_names"],
            ["Alice Example", "Bob Example"],
        )
        self.assertEqual(
            evidence["frame_evidence"][0]["faces"][0]["mapping_status"],
            "mapped",
        )

    def test_talknet_compares_scores_at_each_timestamp_not_across_time(self):
        prediction_data = talknet_frames([
            [(1, 3.0), (2, 2.0)]
            for _ in range(5)
        ] + [
            [(1, 0.3), (2, 0.8)]
            for _ in range(5)
        ])

        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            named_track_intervals(),
            prediction_data,
        )

        self.assertFalse(evidence["confident"])
        self.assertIsNone(evidence["speaker_name"])
        self.assertEqual(evidence["ranked_names"], [])
        self.assertEqual(
            {
                item["speaker_name"]: item["unique_max_frame_count"]
                for item in evidence["ranked_candidates"]
            },
            {"Alice Example": 5, "Bob Example": 5},
        )

    def test_talknet_identity_requires_live_camera_motion(self):
        prediction_data = talknet_frames([
            [(1, 1.2)]
            for _ in range(10)
        ])
        timestamps = named_track_intervals()
        timestamps["speaker_intervals"] = []

        static_camera = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            prediction_data,
            live_camera_timeline(motion_camera_on=False),
        )
        moving_camera = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            prediction_data,
            live_camera_timeline(),
        )

        self.assertFalse(static_camera["confident"])
        self.assertEqual(
            static_camera["frame_evidence"][0]["faces"][0]["mapping_status"],
            "camera_not_live_or_unverified",
        )
        self.assertFalse(
            static_camera["frame_evidence"][0]["faces"][0][
                "gallery_layout_verified"
            ]
        )
        self.assertTrue(moving_camera["confident"])
        self.assertEqual(moving_camera["speaker_name"], "Alice Example")

    def test_complete_named_gallery_verifies_live_camera_without_mic_timeline(self):
        labels = []
        for frame_index in range(10):
            timestamp = frame_index / 10.0
            for tile_index in range(12):
                row, column = divmod(tile_index, 4)
                labels.append({
                    "tile_index": tile_index,
                    "row": row,
                    "column": column,
                    "tile_box": {
                        "x1": column * 100,
                        "y1": row * 100,
                        "x2": (column + 1) * 100,
                        "y2": (row + 1) * 100,
                    },
                    "timestamp_seconds": timestamp,
                    "speaker_name": (
                        "Alice Example"
                        if tile_index == 0
                        else "Participant {}".format(tile_index)
                    ),
                    "ocr_confidence": 0.95,
                })
        timestamps = {
            "speaker_intervals": [],
            "tile_labels": labels,
        }

        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            talknet_frames([[(1, 1.2)] for _ in range(10)]),
            live_camera_timeline(motion_camera_on=False),
        )

        self.assertTrue(evidence["confident"])
        self.assertEqual(evidence["speaker_name"], "Alice Example")
        face = evidence["frame_evidence"][0]["faces"][0]
        self.assertTrue(face["gallery_layout_verified"])
        self.assertEqual(
            face["mapping_status"],
            "mapped_verified_multi_person_gallery",
        )

    def test_frame_ranked_talknet_winner_controls_named_turn(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 1.0,
                "text": "spoken words",
                "words": [{
                    "text": "spoken words",
                    "start": 0.0,
                    "end": 1.0,
                }],
            }],
        })
        timestamps = named_track_intervals()
        timestamps["speaker_intervals"] = []
        segments, evidence = build_named_segments(
            diarization,
            live_camera_timeline(),
            timestamps,
            talknet_predictions=talknet_frames([
                [(1, 1.2), (2, 0.4)]
                for _ in range(10)
            ]),
        )

        self.assertEqual(segments[0]["speaker_name"], "Alice Example")
        self.assertEqual(
            segments[0]["speaker_name_source"],
            "camera_on_talknet_ranked",
        )
        self.assertTrue(
            evidence["turns"][0]["talknet_visual_evidence"]["confident"]
        )

    def test_equal_positive_talknet_scores_remain_unresolved(self):
        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            named_track_intervals(),
            talknet_frames([
                [(1, 0.8), (2, 0.8)]
                for _ in range(10)
            ]),
        )

        self.assertFalse(evidence["confident"])
        self.assertIsNone(evidence["speaker_name"])
        self.assertEqual(evidence["ranked_names"], [])
        self.assertEqual(
            evidence["frame_evidence"][0]["status"],
            "tied_positive_maximum",
        )

    def test_missing_or_negative_talknet_scores_do_not_confirm_visual_identity(self):
        missing_score_data = talknet_frames([
            [
                {"track_id": 1, "raw_score": None, "speaking": True},
                {"track_id": 2, "raw_score": None, "speaking": False},
            ]
            for _ in range(10)
        ])
        negative_score_data = talknet_frames([
            [(1, -0.1), (2, -0.5)]
            for _ in range(10)
        ])

        missing = rank_talknet_visual_candidates(
            talknet_turn(),
            named_track_intervals(),
            missing_score_data,
        )
        negative = rank_talknet_visual_candidates(
            talknet_turn(),
            named_track_intervals(),
            negative_score_data,
        )

        self.assertFalse(missing["confident"])
        self.assertEqual(
            missing["frame_evidence"][0]["status"],
            "incomplete_or_inconsistent_raw_evidence",
        )
        self.assertFalse(negative["confident"])
        self.assertIsNone(negative["speaker_name"])

    def test_unmapped_strongest_track_is_not_replaced_by_a_weaker_named_face(self):
        timestamps = {
            "speaker_intervals": [
                interval
                for interval in named_track_intervals()["speaker_intervals"]
                if interval["track_id"] == 2
            ],
            "tile_labels": [
                label
                for label in named_track_intervals()["tile_labels"]
                if label["tile_index"] == 1
            ],
        }
        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            talknet_frames([
                [(1, 1.5), (2, 0.3)]
                for _ in range(10)
            ]),
        )

        self.assertFalse(evidence["confident"])
        self.assertIsNone(evidence["speaker_name"])
        self.assertEqual(
            evidence["frame_evidence"][0]["status"],
            "face_center_outside_mapped_tile",
        )

    def test_visual_name_is_not_extrapolated_from_another_layout_timestamp(self):
        timestamps = named_track_intervals()

    def test_reconstructs_legacy_ordered_tile_groups_at_reference_timestamps(self):
        timestamps = named_track_intervals()
        references = []
        for label in timestamps["tile_labels"]:
            label.pop("timestamp_seconds")
            if label["tile_index"] == 0:
                references.append(
                    len(references) / 10.0
                )
        timestamps["layout_validation_seconds"] = references

        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            talknet_frames([
                [(1, 1.2), (2, 0.4)]
                for _ in range(10)
            ]),
        )

        self.assertTrue(evidence["confident"])
        self.assertEqual(
            evidence["frame_evidence"][0]["faces"][0]["participant_name"],
            "Alice Example",
        )
        timestamps["tile_labels"] = timestamps["tile_labels"][:2]
        timestamps["layout_validation_seconds"] = [0.0]
        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            talknet_frames([
                [(1, 1.2), (2, 0.4)]
                for _ in range(10)
            ]),
        )

        self.assertFalse(evidence["confident"])
        self.assertEqual(
            evidence["frame_evidence"][1]["faces"][0]["mapping_status"],
            "missing_timestamped_tile_labels",
        )

    def test_fractional_frame_number_cannot_match_track_tile_observation(self):
        timestamps = named_track_intervals()
        timestamps["track_tile_observations"] = [{
            "frame_number": 0.5,
            "timestamp_seconds": 0.0,
            "track_id": 1,
            "mapping_status": "mapped",
            "speaker_name": "Alice Example",
            "tile_index": 0,
            "raw_score": 1.2,
            "speaking": True,
            "face_box": {"x1": 10, "y1": 10, "x2": 30, "y2": 30},
            "tile_box": {"x1": 0, "y1": 0, "x2": 40, "y2": 40},
        }]

        with self.assertRaisesRegex(ValueError, "frame number must be an integer"):
            rank_talknet_visual_candidates(
                talknet_turn(),
                timestamps,
                talknet_frames([[(1, 1.2), (2, 0.4)]]),
            )

    def test_transcript_text_is_preserved_without_normalization(self):
        original_text = "  Original   transcript text.  "
        normalized = normalize_transcript({
            "conversation": [{
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 1.0,
                "text": original_text,
                "words": [{
                    "text": "Original",
                    "start": 0.0,
                    "end": 0.3,
                }],
            }],
        })

        self.assertEqual(normalized["turns"][0]["text"], original_text)

    def test_face_center_must_belong_to_the_saved_participant_tile(self):
        timestamps = named_track_intervals()
        for interval in timestamps["speaker_intervals"]:
            if interval["track_id"] == 1:
                interval["tile_box"] = {
                    "x1": 40,
                    "y1": 40,
                    "x2": 80,
                    "y2": 80,
                }
        for label in timestamps["tile_labels"]:
            if label["tile_index"] == 0:
                label["tile_box"] = {
                    "x1": 40,
                    "y1": 40,
                    "x2": 80,
                    "y2": 80,
                }
        evidence = rank_talknet_visual_candidates(
            talknet_turn(),
            timestamps,
            talknet_frames([
                [(1, 1.2), (2, 0.4)]
                for _ in range(10)
            ]),
        )

        self.assertFalse(evidence["confident"])
        self.assertEqual(
            evidence["frame_evidence"][0]["faces"][0]["mapping_status"],
            "face_center_outside_mapped_tile",
        )

    def test_weak_talknet_visual_evidence_falls_back_to_webcam_off_candidates(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 1.0,
                "text": "spoken words",
                "words": [{
                    "text": "spoken words",
                    "start": 0.0,
                    "end": 1.0,
                }],
            }],
        })
        timeline = {
            "tiles": {
                "Alice Example": [tile_interval(0.0, 1.0, mic_on=True)],
            },
        }
        predictions = talknet_frames([
            [(1, 0.5), (2, 0.5)]
            for _ in range(10)
        ])
        predictions["video"] = "meeting.mp4"
        timestamps = named_track_intervals()

        segments, evidence = build_named_segments(
            diarization,
            timeline,
            timestamps,
            talknet_predictions=predictions,
        )

        self.assertFalse(
            evidence["turns"][0]["talknet_visual_evidence"]["confident"]
        )
        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertEqual(
            project_named_segments(segments)[0]["speaker_name"],
            ["Unknown"],
        )

    def test_loads_only_confirmed_names_for_speakers_in_diarization(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "confirmed.json"
            path.write_text(
                json.dumps({"SPEAKER_00": "Alice Example"}),
                encoding="utf-8",
            )
            diarization = {
                "turns": [{"speaker_id": "SPEAKER_00"}],
            }

            names = _load_confirmed_speaker_names(path, diarization)

        self.assertEqual(names, {"SPEAKER_00": "Alice Example"})

    def test_confirmed_name_for_missing_speaker_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "confirmed.json"
            path.write_text(
                json.dumps({"SPEAKER_01": "Alice Example"}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "absent from this diarization"):
                _load_confirmed_speaker_names(
                    path,
                    {"turns": [{"speaker_id": "SPEAKER_00"}]},
                )

    def test_normalizes_external_conversation_word_schema(self):
        diarization = normalize_transcript({
            "recording_id": "recording",
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 2.0,
                "end": 3.0,
                "text": "hello",
                "words": [{"text": "hello", "start": 2.1, "end": 2.8}],
            }],
        })

        self.assertEqual(diarization["recording_id"], "recording")
        self.assertEqual(diarization["turns"][0]["words"][0]["speaker_id"], "SPEAKER_00")

    def test_selects_two_minute_range_and_keeps_source_timestamps(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_BEFORE",
                    "speaker_id": "SPEAKER_00",
                    "start": 60.0,
                    "end": 61.0,
                    "text": "before",
                    "words": [{"text": "before", "start": 60.0, "end": 61.0}],
                },
                {
                    "turn_id": "TURN_IN_RANGE",
                    "speaker_id": "SPEAKER_00",
                    "start": 179.0,
                    "end": 181.0,
                    "text": "in range",
                    "words": [
                        {"text": "in", "start": 179.0, "end": 179.5},
                        {"text": "range", "start": 180.0, "end": 181.0},
                    ],
                },
                {
                    "turn_id": "TURN_AFTER",
                    "speaker_id": "SPEAKER_00",
                    "start": 310.0,
                    "end": 311.0,
                    "text": "after",
                    "words": [{"text": "after", "start": 310.0, "end": 311.0}],
                },
            ],
        })

        selected = select_transcript_interval(diarization, 178.0, 120.0)

        self.assertEqual(
            [turn["turn_id"] for turn in selected["turns"]],
            ["TURN_IN_RANGE"],
        )
        self.assertEqual(selected["turns"][0]["words"][0]["start"], 179.0)
        self.assertEqual(selected["analysis_interval"]["end_seconds"], 298.0)

    def test_empty_interval_fails_instead_of_running_without_speech(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_LATE",
                "speaker_id": "SPEAKER_00",
                "start": 180.0,
                "end": 181.0,
                "text": "later",
                "words": [{"text": "later", "start": 180.0, "end": 181.0}],
            }],
        })

        with self.assertRaisesRegex(ValueError, "No timed speech exists"):
            select_transcript_interval(diarization, 0.0, 120.0)

    def test_repeated_interval_candidates_resolve_the_same_speaker_only(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "first",
                    "words": [{"text": "first", "start": 0.0, "end": 1.0}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "start": 2.0,
                    "end": 3.0,
                    "text": "second",
                    "words": [{"text": "second", "start": 2.0, "end": 3.0}],
                },
                {
                    "turn_id": "TURN_3",
                    "speaker_id": "SPEAKER_00",
                    "start": 4.0,
                    "end": 5.0,
                    "text": "third",
                    "words": [{"text": "third", "start": 4.0, "end": 5.0}],
                },
                {
                    "turn_id": "TURN_4",
                    "speaker_id": "SPEAKER_01",
                    "start": 6.0,
                    "end": 7.0,
                    "text": "different speaker",
                    "words": [
                        {"text": "different", "start": 6.0, "end": 6.5},
                        {"text": "speaker", "start": 6.5, "end": 7.0},
                    ],
                },
            ],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    stable_low_confidence_mic_interval(0.0, 1.0),
                    stable_low_confidence_mic_interval(2.0, 3.0),
                ],
                "Other Participant": [
                    tile_interval(0.0, 1.0, mic_on=False),
                    tile_interval(2.0, 3.0, mic_on=False),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(
            [segment["speaker_name"] for segment in segments],
            ["Unknown"] * 3 + ["Unknown"],
        )
        self.assertEqual(
            [segment["speaker_name"] for segment in project_named_segments(segments)],
            [["Unknown"]] * 4,
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["status"],
            "REPEATED_TURN_EVIDENCE",
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["supporting_turn_ids"],
            ["TURN_1", "TURN_2"],
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_01"]["status"],
            "UNKNOWN",
        )

    def test_cross_time_candidate_intersection_can_narrow_identity(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "first",
                    "words": [{"text": "first", "start": 0.0, "end": 1.0}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "start": 2.0,
                    "end": 3.0,
                    "text": "second",
                    "words": [{"text": "second", "start": 2.0, "end": 3.0}],
                },
                {
                    "turn_id": "TURN_3",
                    "speaker_id": "SPEAKER_00",
                    "start": 4.0,
                    "end": 5.0,
                    "text": "third",
                    "words": [{"text": "third", "start": 4.0, "end": 5.0}],
                },
            ],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    stable_low_confidence_mic_interval(0.0, 1.0),
                    stable_low_confidence_mic_interval(2.0, 3.0),
                ],
                "Bob Example": [
                    stable_low_confidence_mic_interval(0.0, 1.0),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(
            [segment["speaker_name"] for segment in segments],
            ["Unknown"] * 3,
        )
        self.assertEqual(
            [segment["speaker_name"] for segment in project_named_segments(segments)],
            [["Unknown"]] * 3,
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["status"],
            "REPEATED_TURN_EVIDENCE",
        )

    def test_conflicting_cross_time_candidates_are_not_resolved(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "first",
                    "words": [{"text": "first", "start": 0.0, "end": 1.0}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "start": 2.0,
                    "end": 3.0,
                    "text": "second",
                    "words": [{"text": "second", "start": 2.0, "end": 3.0}],
                },
                {
                    "turn_id": "TURN_3",
                    "speaker_id": "SPEAKER_00",
                    "start": 4.0,
                    "end": 5.0,
                    "text": "third",
                    "words": [{"text": "third", "start": 4.0, "end": 5.0}],
                },
            ],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    stable_low_confidence_mic_interval(0.0, 1.0),
                ],
                "Bob Example": [
                    stable_low_confidence_mic_interval(2.0, 3.0),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(
            [segment["speaker_name"] for segment in project_named_segments(segments)],
            [["Unknown"], ["Unknown"], ["Unknown"]],
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["status"],
            "CONFLICTING_TURN_EVIDENCE",
        )

    def test_short_unique_mic_anchors_accumulate_across_same_speaker_turns(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "text": "first",
                    "words": [{"text": "first", "start": 0.0, "end": 2.0}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "start": 3.0,
                    "end": 5.0,
                    "text": "second",
                    "words": [{"text": "second", "start": 3.0, "end": 5.0}],
                },
                {
                    "turn_id": "TURN_3",
                    "speaker_id": "SPEAKER_00",
                    "start": 6.0,
                    "end": 7.5,
                    "text": "third",
                    "words": [{"text": "third", "start": 6.0, "end": 7.5}],
                },
                {
                    "turn_id": "TURN_4",
                    "speaker_id": "SPEAKER_00",
                    "start": 8.0,
                    "end": 9.5,
                    "text": "fourth",
                    "words": [{"text": "fourth", "start": 8.0, "end": 9.5}],
                },
            ],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    tile_interval(0.0, 9.5, mic_on=True),
                ],
                "Bob Example": [
                    tile_interval(0.0, 5.0, mic_on=True),
                    tile_interval(5.0, 9.5, mic_on=False),
                ],
                "Carol Example": [
                    tile_interval(0.0, 2.0, mic_on=True),
                    tile_interval(2.0, 9.5, mic_on=False),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)
        with tempfile.TemporaryDirectory() as temporary_directory:
            profiles = VoiceProfileStore(
                Path(temporary_directory) / "profiles.json",
            )
            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {
                    "SPEAKER_00": {
                        "status": "ok",
                        "speech_seconds": 7.0,
                        "embedding_chunks": 1,
                    },
                },
                profiles,
            )

        self.assertEqual(
            [segment["speaker_name"] for segment in segments],
            ["Unknown"] * 4,
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["status"],
            "UNCONFIRMED_VOICE",
        )
        self.assertNotIn("Alice Example", profiles._profiles)
        self.assertEqual(
            [
                segment["speaker_name"]
                for segment in project_named_segments(segments)
            ],
            [["Unknown"]] * 4,
        )

    def test_partial_run_does_not_propagate_names_to_unobserved_turns(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "first",
                    "words": [{"text": "first", "start": 0.0, "end": 1.0}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "start": 2.0,
                    "end": 3.0,
                    "text": "second",
                    "words": [{"text": "second", "start": 2.0, "end": 3.0}],
                },
                {
                    "turn_id": "TURN_3",
                    "speaker_id": "SPEAKER_00",
                    "start": 4.0,
                    "end": 5.0,
                    "text": "third",
                    "words": [{"text": "third", "start": 4.0, "end": 5.0}],
                },
            ],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    tile_interval(0.0, 1.0, mic_on=True),
                    tile_interval(2.0, 3.0, mic_on=True),
                ],
                "Other Participant": [
                    tile_interval(0.0, 1.0, mic_on=False),
                    tile_interval(2.0, 3.0, mic_on=False),
                ],
            },
        }

        segments, _ = build_named_segments(
            diarization,
            timeline,
            allow_global_propagation=False,
        )

        self.assertEqual(
            [segment["speaker_name"] for segment in segments],
            ["Unknown", "Unknown", "Unknown"],
        )

    def test_multiple_unmuted_tiles_do_not_guess_a_name(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Alice Example": [tile_interval(0.0, 2.0, mic_on=True)],
                "Bob Example": [tile_interval(0.0, 2.0, mic_on=True)],
                "Visible Silent Attendee": [
                    tile_interval(0.0, 2.0, mic_on=True, camera_on=True),
                ],
                "Muted Participant": [
                    tile_interval(0.0, 2.0, mic_on=False),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Alice Example", "Bob Example"],
        )
        self.assertEqual(
            segments[0]["candidate_source"],
            "webcam_off_unmuted_mic_during_speech",
        )
        self.assertTrue(all(
            candidate["camera_on"] is False
            and candidate["mic_on"] is True
            and candidate["validated"] is True
            for candidate in segments[0]["candidate_evidence"]
        ))
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["status"],
            "UNKNOWN",
        )

    def test_single_unmuted_camera_off_mic_is_a_candidate_not_identity(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    tile_interval(0.0, 2.0, mic_on=True),
                ],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Alice Example"],
        )

    def test_candidate_names_are_limited_to_each_speech_timestamp(self):
        diarization = normalize_transcript({
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "first",
                    "words": [{"text": "first", "start": 0.0, "end": 1.0}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "start": 2.0,
                    "end": 3.0,
                    "text": "second",
                    "words": [{"text": "second", "start": 2.0, "end": 3.0}],
                },
            ],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    tile_interval(0.0, 1.0, mic_on=True),
                    tile_interval(2.0, 3.0, mic_on=False),
                ],
                "Bob Example": [
                    tile_interval(0.0, 1.0, mic_on=False),
                    tile_interval(2.0, 3.0, mic_on=True),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(
            [segment["speaker_name"] for segment in segments],
            ["Unknown", "Unknown"],
        )
        self.assertEqual(
            [segment["speaker_id"] for segment in segments],
            ["SPEAKER_00", "SPEAKER_00"],
        )
        self.assertEqual(
            [segment["speaker_name_candidates"] for segment in segments],
            [["Alice Example"], ["Bob Example"]],
        )
        self.assertEqual(
            evidence["speakers"]["SPEAKER_00"]["status"],
            "CONFLICTING_TURN_EVIDENCE",
        )

    def test_very_short_unmuted_interval_is_not_a_fallback_candidate(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Short Candidate": [
                    tile_interval(0.0, 0.8, mic_on=True),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertNotIn(
            "speaker_name_candidates",
            segments[0],
        )
        self.assertEqual(
            evidence["turns"][0]["mic_candidate_evidence"],
            [],
        )

    def test_weak_visual_match_falls_back_to_off_mic_candidate(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 4.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 4.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Camera Off Candidate": [
                    tile_interval(0.0, 4.0, mic_on=True),
                ],
            },
        }
        speaker_timestamps = {
            "speaker_intervals": [{
                "speaker_name": "Weak Visual Name",
                "start": 0.0,
                "end": 1.0,
            }],
        }

        segments, evidence = build_named_segments(
            diarization,
            timeline,
            speaker_timestamps,
        )

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Camera Off Candidate"],
        )
        self.assertEqual(
            evidence["turns"][0]["method"],
            "unique_mic_on_during_speech",
        )

    def test_state_change_uses_only_verified_overlap_with_speech(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    tile_interval(0.0, 1.0, mic_on=True),
                    tile_interval(1.0, 2.0, mic_on=False),
                ],
                "Outside Participant": [
                    tile_interval(2.0, 3.0, mic_on=True),
                ],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Alice Example"],
        )
        self.assertEqual(
            segments[0]["candidate_evidence"][0]["overlap_seconds"],
            1.0,
        )

    def test_low_confidence_mic_state_does_not_assign_a_name(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        low_confidence_tile = tile_interval(0.0, 2.0, mic_on=True)
        low_confidence_tile["confidence"] = 0.632
        low_confidence_tile["mic_icon_score"] = 0.3679
        low_confidence_tile["mic_icon_agreement"] = 0.667
        low_confidence_tile["mic_icon_samples"] = 3
        timeline = {
            "tiles": {
                "Alice Example": [low_confidence_tile],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertNotIn("speaker_name_candidates", segments[0])

    def test_candidate_fallback_uses_icons_despite_motion_conflict(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        conflict = tile_interval(0.0, 2.0, mic_on=True)
        conflict["camera_state_conflict"] = True
        low_camera_confidence = tile_interval(0.0, 2.0, mic_on=True)
        low_camera_confidence["camera_confidence"] = 0.5
        unknown_camera = tile_interval(0.0, 2.0, mic_on=True)
        unknown_camera["camera_on"] = None
        timeline = {
            "tiles": {
                "Conflicting Camera State": [conflict],
                "Low Confidence Camera State": [low_camera_confidence],
                "Unknown Camera State": [unknown_camera],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Conflicting Camera State"],
        )

    def test_low_mic_confidence_with_stable_icon_absence_is_a_candidate(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 185.446,
                "end": 185.846,
                "text": "We",
                "words": [{
                    "text": "We",
                    "start": 185.446,
                    "end": 185.846,
                }],
            }],
        })
        benjamin = tile_interval(
            184.846,
            186.346,
            mic_on=True,
            confidence=0.632,
            mic_icon_score=0.3679,
            camera_confidence=0.832,
            camera_icon_score=0.8317,
        )
        benjamin["mic_icon_agreement"] = 1.0
        benjamin["mic_icon_samples"] = 3
        benjamin["mic_icon_validation_source"] = (
            "saved_low_confidence_diagnostic_crops"
        )
        benjamin["camera_state_conflict"] = True
        timeline = {"tiles": {"Benjamin Piscoya": [benjamin]}}

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertNotIn("speaker_name_candidates", segments[0])
        self.assertEqual(
            evidence["turns"][0]["mic_candidate_evidence"],
            [],
        )

    def test_muted_camera_off_participant_is_not_a_candidate(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Muted Webcam-Off Participant": [
                    tile_interval(0.0, 2.0, mic_on=False),
                ],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertNotIn("speaker_name_candidates", segments[0])

    def test_multiple_eligible_webcam_off_participants_are_preserved(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "speech",
                "words": [{"text": "speech", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Alex Example": [tile_interval(0.0, 2.0, mic_on=True)],
                "Benjamin Example": [
                    tile_interval(0.0, 2.0, mic_on=True),
                ],
                "Muted Example": [tile_interval(0.0, 2.0, mic_on=False)],
                "Webcam-On Example": [
                    tile_interval(0.0, 2.0, mic_on=True, camera_on=True),
                ],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Alex Example", "Benjamin Example"],
        )

    def test_unique_highlight_is_candidate_until_cross_time_verified(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_01",
                "start": 0.0,
                "end": 2.0,
                "text": "hello",
                "words": [{"text": "hello", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Camera Off Speaker": [
                    tile_interval(0.0, 2.0, mic_on=True, highlight=True),
                ],
                "Other Participant": [
                    tile_interval(0.0, 2.0, mic_on=False),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertEqual(
            segments[0]["speaker_name_candidates"],
            ["Camera Off Speaker"],
        )
        self.assertEqual(
            evidence["turns"][0]["method"],
            "active_highlight_border+unique_mic_on_during_speech",
        )

    def test_unmuted_camera_on_tile_without_visual_match_is_not_named(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_01",
                "start": 0.0,
                "end": 4.0,
                "text": "hello",
                "words": [{"text": "hello", "start": 0.0, "end": 4.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Visible Silent Attendee": [
                    tile_interval(
                        0.0,
                        4.0,
                        mic_on=True,
                        highlight=True,
                        camera_on=True,
                    ),
                ],
            },
        }

        segments, evidence = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertIsNone(evidence["turns"][0]["candidate_name"])

    def test_overlapping_audio_turn_is_not_assigned_from_tile_state(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_01",
                "start": 0.0,
                "end": 2.0,
                "text": "overlap",
                "overlap": True,
                "words": [{"text": "overlap", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Alice Example": [
                    tile_interval(0.0, 2.0, mic_on=True, highlight=True),
                ],
            },
        }

        segments, _ = build_named_segments(diarization, timeline)

        self.assertEqual(segments[0]["speaker_name"], "Unknown")

    def test_existing_camera_on_visual_match_takes_precedence(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_01",
                "start": 0.0,
                "end": 2.0,
                "text": "hello",
                "words": [{"text": "hello", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Other Participant": [
                    tile_interval(0.0, 2.0, mic_on=True),
                ],
            },
        }
        speaker_timestamps = {
            "speaker_intervals": [{
                "speaker_name": "Camera On Name",
                "start": 0.0,
                "end": 2.0,
                "mean_raw_score": 2.0,
                "max_raw_score": 3.0,
                "raw_score_available": True,
            }],
        }

        segments, evidence = build_named_segments(
            diarization,
            timeline,
            speaker_timestamps,
        )

        self.assertEqual(segments[0]["speaker_name"], "Camera On Name")
        self.assertEqual(
            evidence["turns"][0]["method"],
            "camera_on_visual_track",
        )

    def test_truncated_visual_name_stays_unresolved(self):
        diarization = normalize_transcript({
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_01",
                "start": 0.0,
                "end": 2.0,
                "text": "hello",
                "words": [{"text": "hello", "start": 0.0, "end": 2.0}],
            }],
        })
        timeline = {
            "tiles": {
                "Other Participant": [
                    tile_interval(0.0, 2.0, mic_on=False),
                ],
            },
        }
        speaker_timestamps = {
            "speaker_intervals": [{
                "speaker_name": "Cr Grahame Webbe...",
                "start": 0.0,
                "end": 2.0,
                "mean_raw_score": 2.0,
                "max_raw_score": 3.0,
                "raw_score_available": True,
            }],
        }

        segments, evidence = build_named_segments(
            diarization,
            timeline,
            speaker_timestamps,
        )

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertTrue(evidence["turns"][0]["visual_evidence"]["name_unresolved"])


if __name__ == "__main__":
    unittest.main()
