import unittest

from diarization.time_format import format_timestamp
from main import add_formatted_timestamps


class TimestampFormatTests(unittest.TestCase):
    def test_formats_hours_minutes_seconds_and_milliseconds(self):
        self.assertEqual(format_timestamp(3661.234), "01:01:01.234")

    def test_does_not_wrap_after_a_day(self):
        self.assertEqual(format_timestamp(90061.007), "25:01:01.007")

    def test_rejects_negative_timestamps(self):
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            format_timestamp(-0.001)

    def test_formats_diarization_times_idempotently(self):
        diarization = {
            "source_interval": {},
            "turns": [
                {
                    "start": 3600.0,
                    "end": 3601.25,
                    "words": [{"start": 3600.0, "end": 3600.5}],
                },
            ],
        }

        self.assertTrue(add_formatted_timestamps(diarization, 3601.25))
        self.assertEqual(
            diarization["source_interval"]["end_timestamp"],
            "01:00:01.250",
        )
        self.assertEqual(
            diarization["turns"][0]["words"][0]["start_timestamp"],
            "01:00:00.000",
        )
        self.assertFalse(add_formatted_timestamps(diarization, 3601.25))


if __name__ == "__main__":
    unittest.main()
