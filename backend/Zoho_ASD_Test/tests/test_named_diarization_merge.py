import unittest

from diarization.merge_named_diarization import (
    build_named_segments,
    infer_speaker_names,
)


class NamedDiarizationMergeTests(unittest.TestCase):
    def test_missing_or_weak_raw_score_does_not_confirm_visual_identity(self):
        diarization = {
            "turns": [{
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 1.0,
                "text": "hello",
                "words": [{"speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.0}],
            }],
        }
        for interval in (
            {"speaker_name": "Alice", "track_id": 1, "start": 0.0, "end": 1.0},
            {"speaker_name": "Alice", "track_id": 1, "start": 0.0, "end": 1.0, "mean_raw_score": -1.0, "max_raw_score": -0.1, "raw_score_available": True},
        ):
            turn_names, evidence = infer_speaker_names(
                diarization,
                {"speaker_intervals": [interval]},
            )
            self.assertEqual(turn_names, ["Unknown"])
            self.assertFalse(evidence[0]["raw_score_positive"])
            self.assertFalse(evidence[0]["confident"])

    def test_competing_active_face_remains_unresolved(self):
        diarization = {
            "turns": [{
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 1.0,
                "text": "hello",
                "words": [{"speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.0}],
            }],
        }
        speaker_timestamps = {
            "speaker_intervals": [{
                "speaker_name": "Alice",
                "track_id": 1,
                "start": 0.0,
                "end": 1.0,
                "mean_raw_score": 2.0,
                "max_raw_score": 3.0,
                "raw_score_available": True,
                "raw_score_competing": True,
            }],
        }

        turn_names, evidence = infer_speaker_names(
            diarization,
            speaker_timestamps,
        )

        self.assertEqual(turn_names, ["Unknown"])
        self.assertTrue(evidence[0]["raw_score_competing"])
        self.assertFalse(evidence[0]["confident"])

    def test_emits_requested_final_schema_with_numeric_seconds(self):
        diarization = {
            "turns": [
                {
                    "speaker_id": "SPEAKER_01",
                    "start": 0.0,
                    "end": 4.0,
                    "text": "hello there",
                    "words": [
                        {
                            "speaker_id": "SPEAKER_01",
                            "start": 0.0,
                            "end": 1.0,
                            "word": "hello",
                        },
                        {
                            "speaker_id": "SPEAKER_01",
                            "start": 3.0,
                            "end": 4.0,
                            "word": "there",
                        },
                    ],
                },
            ],
        }
        speaker_timestamps = {
            "speaker_intervals": [
                {
                    "speaker_name": "Jim Mylchre...",
                    "track_id": 5,
                    "start": 0.0,
                    "end": 1.0,
                    "mean_raw_score": 2.0,
                    "max_raw_score": 3.0,
                    "raw_score_available": True,
                },
                {
                    "speaker_name": "Jim Mylchre...",
                    "track_id": 23,
                    "start": 3.0,
                    "end": 4.0,
                    "mean_raw_score": 2.0,
                    "max_raw_score": 3.0,
                    "raw_score_available": True,
                },
            ],
        }

        turn_names, _ = infer_speaker_names(diarization, speaker_timestamps)
        named = build_named_segments(diarization, turn_names)

        self.assertEqual(turn_names, ["Jim Mylchre..."])
        self.assertEqual(
            named,
            [{
                "start": 0.0,
                "end": 4.0,
                "speaker_name": "Jim Mylchre...",
                "text": "hello there",
            }],
        )

    def test_leaves_name_unknown_when_candidates_are_tied(self):
        diarization = {
            "turns": [
                {
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "text": "hello",
                    "words": [
                        {
                            "speaker_id": "SPEAKER_00",
                            "start": 0.0,
                            "end": 2.0,
                            "word": "hello",
                        },
                    ],
                },
            ],
        }
        speaker_timestamps = {
            "speaker_intervals": [
                {"speaker_name": "Alice", "track_id": 1, "start": 0.0, "end": 2.0},
                {"speaker_name": "Bob", "track_id": 2, "start": 0.0, "end": 2.0},
            ],
        }

        turn_names, evidence = infer_speaker_names(diarization, speaker_timestamps)

        self.assertEqual(turn_names, ["Unknown"])
        self.assertFalse(evidence[0]["confident"])

    def test_preserves_numeric_seconds_and_omits_display_timestamps(self):
        diarization = {
            "turns": [
                {
                    "speaker_id": "SPEAKER_00",
                    "start": 127.85,
                    "end": 129.071,
                    "text": "unknown speaker",
                    "words": [],
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "start": 12.0,
                    "end": 13.5,
                    "text": "known speaker",
                    "words": [],
                },
            ],
        }

        named = build_named_segments(diarization, ["Unknown", "Alice"])

        self.assertEqual(
            named,
            [
                {
                    "start": 127.85,
                    "end": 129.071,
                    "speaker_name": "Unknown",
                    "text": "unknown speaker",
                },
                {
                    "start": 12.0,
                    "end": 13.5,
                    "speaker_name": "Alice",
                    "text": "known speaker",
                },
            ],
        )

    def test_infers_names_per_turn_even_when_audio_speaker_id_is_shared(self):
        diarization = {
            "turns": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_03",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "hello",
                    "words": [
                        {"speaker_id": "SPEAKER_03", "start": 0.0, "end": 1.0},
                    ],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_03",
                    "start": 5.0,
                    "end": 6.0,
                    "text": "there",
                    "words": [
                        {"speaker_id": "SPEAKER_03", "start": 5.0, "end": 6.0},
                    ],
                },
            ],
        }
        speaker_timestamps = {
            "speaker_intervals": [
                {"speaker_name": "Alice", "track_id": 1, "start": 0.0, "end": 1.0, "mean_raw_score": 2.0, "max_raw_score": 3.0, "raw_score_available": True},
                {"speaker_name": "Bob", "track_id": 2, "start": 5.0, "end": 6.0, "mean_raw_score": 2.0, "max_raw_score": 3.0, "raw_score_available": True},
            ],
        }

        turn_names, evidence = infer_speaker_names(diarization, speaker_timestamps)
        named = build_named_segments(diarization, turn_names)

        self.assertEqual(turn_names, ["Alice", "Bob"])
        self.assertEqual([segment["speaker_name"] for segment in named], ["Alice", "Bob"])
        self.assertTrue(all(
            set(segment) == {"start", "end", "speaker_name", "text"}
            for segment in named
        ))
        self.assertTrue(all(result["confident"] for result in evidence))

    def test_selects_highest_coverage_candidate_without_requiring_large_margin(self):
        diarization = {
            "turns": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "hello",
                    "words": [
                        {"speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.0},
                    ],
                },
            ],
        }
        speaker_timestamps = {
            "speaker_intervals": [
                {"speaker_name": "Alice", "track_id": 1, "start": 0.0, "end": 0.8},
                {"speaker_name": "Bob", "track_id": 2, "start": 0.0, "end": 0.7},
            ],
        }

        turn_names, evidence = infer_speaker_names(diarization, speaker_timestamps)

        self.assertEqual(turn_names, ["Unknown"])
        self.assertEqual(evidence[0]["speech_coverage"], 0.8)
        self.assertFalse(evidence[0]["confident"])

    def test_aggressive_policy_assigns_unique_candidate_with_weak_overlap(self):
        diarization = {
            "turns": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "hello",
                    "words": [
                        {"speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.0},
                    ],
                },
            ],
        }
        speaker_timestamps = {
            "speaker_intervals": [
                {"speaker_name": "Alice", "track_id": 1, "start": 0.0, "end": 0.1},
                {"speaker_name": "Bob", "track_id": 2, "start": 0.0, "end": 0.05},
            ],
        }

        turn_names, evidence = infer_speaker_names(diarization, speaker_timestamps)

        self.assertEqual(turn_names, ["Unknown"])
        self.assertEqual(evidence[0]["speech_coverage"], 0.1)
        self.assertFalse(evidence[0]["confident"])


if __name__ == "__main__":
    unittest.main()
