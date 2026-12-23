import unittest

from stages.stage6_build_final_transcript import build_final_transcript


class FinalTranscriptTests(unittest.TestCase):
    @staticmethod
    def _frame(timestamp, active_track, active_score, other_track, other_score):
        return {
            "timestamp_seconds": timestamp,
            "faces": [
                {"track_id": active_track, "raw_score": active_score},
                {"track_id": other_track, "raw_score": other_score},
            ],
        }

    def test_maps_transcript_speaker_to_talknet_face_and_ocr_name(self):
        talknet_report = {
            "frames": [
                self._frame(1.0, 7, 0.8, 8, -0.2),
                self._frame(1.1, 7, 0.8, 8, -0.2),
                self._frame(1.2, 7, 0.8, 8, -0.2),
            ],
        }
        ocr_samples = [{
            "timestamp_seconds": 1.0,
            "frame_width": 320,
            "frame_height": 240,
            "detections": [
                {
                    "track_id": "7",
                    "text": "Alice",
                    "confidence": 0.95,
                },
                {
                    "track_id": "8",
                    "text": "Bob",
                    "confidence": 0.95,
                },
            ],
        }]
        segments = [{
            "start": 0.8,
            "end": 1.2,
            "speaker_id": "SPEAKER_00",
            "text": "Hello there.",
        }]

        transcript, speaker_tracks, track_names = build_final_transcript(
            segments,
            talknet_report,
            ocr_samples,
        )

        self.assertEqual(speaker_tracks["SPEAKER_00"], "7")
        self.assertEqual(track_names["7"], "Alice")
        self.assertEqual(transcript, [{
            "start": 0.8,
            "end": 1.2,
            "speaker_name": "Alice",
            "text": "Hello there.",
        }])

    def test_speaker_consensus_resists_one_inconsistent_segment(self):
        segments = [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker_id": "SPEAKER_06",
                "text": "First utterance.",
            },
            {
                "start": 2.0,
                "end": 3.0,
                "speaker_id": "SPEAKER_06",
                "text": "Second utterance.",
            },
            {
                "start": 4.0,
                "end": 5.0,
                "speaker_id": "SPEAKER_06",
                "text": "Third utterance.",
            },
        ]
        talknet_frames = [
            self._frame(0.2, 7, 0.8, 48, -0.2),
            self._frame(0.4, 7, 0.8, 48, -0.2),
            self._frame(0.6, 7, 0.8, 48, -0.2),
            self._frame(2.2, 7, 0.7, 48, -0.1),
            self._frame(2.4, 7, 0.7, 48, -0.1),
            self._frame(2.6, 7, 0.7, 48, -0.1),
            self._frame(4.2, 7, 0.1, 48, 2.0),
            self._frame(4.4, 7, 0.1, 48, 2.0),
            self._frame(4.6, 7, 0.1, 48, 2.0),
        ]
        ocr_samples = [{
            "timestamp_seconds": 0.5,
            "frame_width": 320,
            "frame_height": 240,
            "detections": [
                {"track_id": "7", "text": "Alice", "confidence": 0.95},
                {
                    "track_id": "48",
                    "text": "Cr Clare St Pierre",
                    "confidence": 0.99,
                },
            ],
        }]

        transcript, speaker_tracks, _ = build_final_transcript(
            segments,
            {"frames": talknet_frames},
            ocr_samples,
        )

        self.assertEqual(speaker_tracks, {"SPEAKER_06": "7"})
        self.assertEqual(
            [item["speaker_name"] for item in transcript],
            ["Alice", "Alice", "Alice"],
        )

    def test_uses_segment_time_ocr_when_face_track_changes(self):
        segments = [
            {
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_04",
                "text": "First utterance.",
            },
            {
                "start": 4.0,
                "end": 5.0,
                "speaker_id": "SPEAKER_04",
                "text": "Second utterance.",
            },
        ]
        talknet_frames = [
            self._frame(1.2, 29, 1.2, 30, -0.2),
            self._frame(1.5, 29, 1.2, 30, -0.2),
            self._frame(1.8, 29, 1.2, 30, -0.2),
            self._frame(4.2, 114, 1.0, 115, -0.2),
            self._frame(4.5, 114, 1.0, 115, -0.2),
            self._frame(4.8, 114, 1.0, 115, -0.2),
        ]
        ocr_samples = [
            {
                "timestamp_seconds": 1.5,
                "detections": [{
                    "track_id": "29",
                    "text": "Mayor Jim Mylchre",
                    "confidence": 0.98,
                }],
            },
            {
                "timestamp_seconds": 4.5,
                "detections": [{
                    "track_id": "114",
                    "text": "Cr Grahame Webbe",
                    "confidence": 0.99,
                }],
            },
        ]

        transcript, _, _ = build_final_transcript(
            segments,
            {"frames": talknet_frames},
            ocr_samples,
        )

        self.assertEqual(
            [item["speaker_name"] for item in transcript],
            ["Mayor Jim Mylchre", "Cr Grahame Webbe"],
        )

    def test_normalizes_partial_ocr_against_a_clearer_seen_name(self):
        segments = [
            {
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_01",
                "text": "Clear label.",
            },
            {
                "start": 4.0,
                "end": 5.0,
                "speaker_id": "SPEAKER_02",
                "text": "Clipped label.",
            },
        ]
        talknet_frames = [
            self._frame(1.2, 7, 0.8, 8, -0.2),
            self._frame(1.5, 7, 0.8, 8, -0.2),
            self._frame(1.8, 7, 0.8, 8, -0.2),
            self._frame(4.2, 9, 0.8, 10, -0.2),
            self._frame(4.5, 9, 0.8, 10, -0.2),
            self._frame(4.8, 9, 0.8, 10, -0.2),
        ]
        ocr_samples = [
            {
                "timestamp_seconds": 1.5,
                "detections": [{
                    "track_id": "7",
                    "text": "Marcus Gower",
                    "confidence": 0.99,
                }],
            },
            {
                "timestamp_seconds": 4.5,
                "detections": [{
                    "track_id": "9",
                    "text": "cus Gowe",
                    "confidence": 0.99,
                }],
            },
        ]

        transcript, _, _ = build_final_transcript(
            segments,
            {"frames": talknet_frames},
            ocr_samples,
        )

        self.assertEqual(
            [item["speaker_name"] for item in transcript],
            ["Marcus Gower", "Marcus Gower"],
        )

    def test_uses_strong_speaker_name_when_later_face_evidence_is_weak(self):
        segments = [
            {
                "start": 1.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_05",
                "text": "Known utterance.",
            },
            {
                "start": 4.0,
                "end": 5.0,
                "speaker_id": "SPEAKER_05",
                "text": "Weak face evidence.",
            },
        ]
        talknet_frames = [
            self._frame(1.2, 7, 1.2, 8, -0.2),
            self._frame(1.5, 7, 1.2, 8, -0.2),
            self._frame(1.8, 7, 1.2, 8, -0.2),
            self._frame(4.2, 9, -0.2, 10, -0.4),
            self._frame(4.5, 9, -0.2, 10, -0.4),
            self._frame(4.8, 9, -0.2, 10, -0.4),
        ]
        ocr_samples = [{
            "timestamp_seconds": 1.5,
            "detections": [{
                "track_id": "7",
                "text": "Jason Dawson",
                "confidence": 0.99,
            }],
        }]

        transcript, _, _ = build_final_transcript(
            segments,
            {"frames": talknet_frames},
            ocr_samples,
        )

        self.assertEqual(
            [item["speaker_name"] for item in transcript],
            ["Jason Dawson", "Jason Dawson"],
        )

    def test_strong_speaker_consensus_ignores_one_conflicting_ocr_sample(self):
        segments = [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker_id": "SPEAKER_00",
                "text": "First utterance.",
            },
            {
                "start": 2.0,
                "end": 3.0,
                "speaker_id": "SPEAKER_00",
                "text": "Second utterance.",
            },
            {
                "start": 4.0,
                "end": 5.0,
                "speaker_id": "SPEAKER_00",
                "text": "Inconsistent OCR.",
            },
            {
                "start": 6.0,
                "end": 7.0,
                "speaker_id": "SPEAKER_00",
                "text": "Weak face evidence.",
            },
        ]
        talknet_frames = [
            self._frame(0.2, 7, 0.8, 48, -0.2),
            self._frame(0.4, 7, 0.8, 48, -0.2),
            self._frame(0.6, 7, 0.8, 48, -0.2),
            self._frame(2.2, 7, 0.7, 48, -0.1),
            self._frame(2.4, 7, 0.7, 48, -0.1),
            self._frame(2.6, 7, 0.7, 48, -0.1),
            self._frame(4.2, 7, 0.1, 48, 2.0),
            self._frame(4.4, 7, 0.1, 48, 2.0),
            self._frame(4.6, 7, 0.1, 48, 2.0),
            self._frame(6.2, 7, -0.2, 48, -0.4),
            self._frame(6.4, 7, -0.2, 48, -0.4),
            self._frame(6.6, 7, -0.2, 48, -0.4),
        ]
        ocr_samples = [
            {
                "timestamp_seconds": 0.5,
                "detections": [{
                    "track_id": "7",
                    "text": "Alice",
                    "confidence": 0.99,
                }],
            },
            {
                "timestamp_seconds": 2.5,
                "detections": [{
                    "track_id": "7",
                    "text": "Alice",
                    "confidence": 0.99,
                }],
            },
            {
                "timestamp_seconds": 4.5,
                "detections": [{
                    "track_id": "48",
                    "text": "Cr Clare St Pierre",
                    "confidence": 0.99,
                }],
            },
        ]

        transcript, _, _ = build_final_transcript(
            segments,
            {"frames": talknet_frames},
            ocr_samples,
        )

        self.assertEqual(
            [item["speaker_name"] for item in transcript],
            ["Alice", "Alice", "Alice", "Alice"],
        )

    def test_uses_unknown_when_no_ocr_name_matches_face(self):
        transcript, _, _ = build_final_transcript(
            [{
                "start": 0.8,
                "end": 1.2,
                "speaker_id": "SPEAKER_00",
                "text": "Hello.",
            }],
            {
                "frames": [
                    self._frame(1.0, 7, 0.8, 8, -0.2),
                    self._frame(1.1, 7, 0.8, 8, -0.2),
                    self._frame(1.2, 7, 0.8, 8, -0.2),
                ],
            },
            [],
        )

        self.assertEqual(transcript[0]["speaker_name"], "UNKNOWN")

    def test_rejects_face_evidence_with_too_few_observations(self):
        transcript, speaker_tracks, _ = build_final_transcript(
            [{
                "start": 1.0,
                "end": 1.2,
                "speaker_id": "SPEAKER_00",
                "text": "Very short utterance.",
            }],
            {
                "frames": [
                    self._frame(1.0, 7, 0.9, 8, -0.2),
                    self._frame(1.1, 7, 0.9, 8, -0.2),
                ],
            },
            [{
                "timestamp_seconds": 1.0,
                "detections": [{
                    "track_id": "7",
                    "text": "Alice",
                    "confidence": 1.0,
                }],
            }],
        )

        self.assertEqual(speaker_tracks, {})
        self.assertEqual(transcript[0]["speaker_name"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
