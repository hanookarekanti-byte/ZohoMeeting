import unittest

from diarization.run_talknet_speech_windows import (
    build_speech_windows,
    extract_speaker_intervals,
)


class SpeechWindowSelectionTests(unittest.TestCase):
    def test_merges_word_times_pads_context_and_clips_to_duration(self):
        diarization = {
            "turns": [
                {
                    "turn_id": "TURN_1",
                    "words": [
                        {"start": 2.0, "end": 3.0},
                        {"start": 3.6, "end": 4.0},
                        {"start": 8.0, "end": 9.0},
                    ],
                },
            ],
        }

        windows = build_speech_windows(
            diarization,
            duration_seconds=9.4,
            padding_seconds=0.5,
            merge_gap_seconds=0.8,
        )

        self.assertEqual(
            windows,
            [
                {
                    "start_seconds": 1.5,
                    "end_seconds": 4.5,
                    "start_timestamp": "00:00:01.500",
                    "end_timestamp": "00:00:04.500",
                },
                {
                    "start_seconds": 7.5,
                    "end_seconds": 9.4,
                    "start_timestamp": "00:00:07.500",
                    "end_timestamp": "00:00:09.400",
                },
            ],
        )

    def test_requires_timed_words_to_run_talknet(self):
        with self.assertRaisesRegex(RuntimeError, "no timed words"):
            build_speech_windows({"turns": []}, duration_seconds=60.0)

    def test_extracts_only_sufficiently_long_speaking_intervals(self):
        frames = [
            {
                "frame_number": frame_number,
                "timestamp_seconds": frame_number / 10,
                "faces": [
                    {
                        "track_id": 3,
                        "speaking": frame_number < 14,
                        "raw_score": 0.7,
                    },
                ],
            }
            for frame_number in range(10, 14)
        ]
        frames.extend([
            {
                "frame_number": 20,
                "timestamp_seconds": 2.0,
                "faces": [
                    {"track_id": 3, "speaking": True, "raw_score": 0.8},
                ],
            },
            {
                "frame_number": 21,
                "timestamp_seconds": 2.1,
                "faces": [
                    {"track_id": 3, "speaking": True, "raw_score": 0.8},
                ],
            },
        ])

        intervals = extract_speaker_intervals(frames, source_fps=10.0)

        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0]["track_id"], 3)
        self.assertEqual(intervals[0]["start_seconds"], 1.0)
        self.assertEqual(intervals[0]["end_seconds"], 1.4)
        self.assertEqual(intervals[0]["predicted_frames"], 4)
        self.assertEqual(intervals[0]["start_timestamp"], "00:00:01.000")
        self.assertEqual(intervals[0]["end_timestamp"], "00:00:01.400")
        self.assertEqual(intervals[0]["mean_raw_score"], 0.7)
        self.assertEqual(intervals[0]["max_raw_score"], 0.7)
        self.assertTrue(intervals[0]["raw_score_available"])
        self.assertIn("scores >= 0", intervals[0]["raw_score_semantics"])


if __name__ == "__main__":
    unittest.main()
