import unittest
from pathlib import Path

import config


class OutputPathTests(unittest.TestCase):
    def test_video_outputs_are_separated_by_video_name(self):
        first = config.output_dir_for_video(
            Path(r"D:\recordings\team_meeting.mp4")
        )
        second = config.output_dir_for_video(
            Path(r"D:\recordings\client_demo.mp4")
        )

        self.assertEqual(
            first,
            config.OUTPUT_ROOT_DIR / "team_meeting",
        )
        self.assertEqual(
            second,
            config.OUTPUT_ROOT_DIR / "client_demo",
        )
        self.assertNotEqual(first, second)
