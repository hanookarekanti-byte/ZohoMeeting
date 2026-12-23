import unittest

from extract_participant_names import (
    _clamp_end_to_frame_duration,
    extract_detections,
)


class ParticipantOcrTests(unittest.TestCase):
    def test_cleans_paddle_ocr_text_and_discards_title_only_fragments(self):
        results = [{
            "res": {
                "rec_texts": ["Cr", "Cr Clare St Pierre |"],
                "rec_scores": [0.98, 0.96],
            },
        }]

        self.assertEqual(
            extract_detections(results),
            [{
                "text": "Cr Clare St Pierre",
                "confidence": 0.96,
            }],
        )

    def test_formats_dotted_zoom_display_names(self):
        results = [{
            "res": {
                "rec_texts": ["jason.dawson"],
                "rec_scores": [0.99],
            },
        }]

        self.assertEqual(
            extract_detections(results),
            [{
                "text": "Jason Dawson",
                "confidence": 0.99,
            }],
        )

    def test_clamps_container_duration_rounding_at_end_of_video(self):
        frame_duration = 187144 / 30

        self.assertEqual(
            _clamp_end_to_frame_duration(6238.227, frame_duration, 30),
            frame_duration,
        )

    def test_rejects_end_time_beyond_frame_rounding_tolerance(self):
        frame_duration = 187144 / 30

        with self.assertRaisesRegex(ValueError, "exceeds video duration"):
            _clamp_end_to_frame_duration(
                frame_duration + 0.2,
                frame_duration,
                30,
            )


if __name__ == "__main__":
    unittest.main()
