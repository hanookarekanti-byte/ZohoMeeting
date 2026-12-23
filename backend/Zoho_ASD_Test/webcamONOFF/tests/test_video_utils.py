import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from webcamONOFF import video_utils


class VideoDurationTests(unittest.TestCase):
    def test_uses_format_duration_when_available(self):
        with (
            patch.object(video_utils.shutil, "which", return_value="ffprobe"),
            patch.object(
                video_utils.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="309.25\n"),
            ) as run,
        ):
            duration = video_utils.video_duration_seconds(Path("video.webm"))

        self.assertEqual(duration, 309.25)
        run.assert_called_once()

    def test_falls_back_to_video_packet_timestamps_when_format_duration_is_na(self):
        results = [
            SimpleNamespace(stdout="N/A\n"),
            SimpleNamespace(
                stdout=(
                    "0.000000,N/A\n"
                    "308.999000,0.001000\n"
                    "309.195000,0.001000\n"
                )
            ),
        ]
        with (
            patch.object(video_utils.shutil, "which", return_value="ffprobe"),
            patch.object(
                video_utils.subprocess,
                "run",
                side_effect=results,
            ) as run,
        ):
            duration = video_utils.video_duration_seconds(Path("video.webm"))

        self.assertAlmostEqual(duration, 309.196)
        self.assertEqual(run.call_count, 2)
        self.assertIn("-show_packets", run.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
