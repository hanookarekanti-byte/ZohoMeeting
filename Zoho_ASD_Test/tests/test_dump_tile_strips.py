import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from diarization import dump_tile_strips


class DumpTileStripsTests(unittest.TestCase):
    def test_parse_times_accepts_non_negative_unique_seconds(self):
        self.assertEqual(dump_tile_strips.parse_times("5, 60,120"), [5, 60, 120])

    def test_parse_times_rejects_bad_negative_and_duplicate_values(self):
        for value in ("", "1,nope", "-1,2", "5,5"):
            with self.subTest(value=value):
                with self.assertRaises(dump_tile_strips.argparse.ArgumentTypeError):
                    dump_tile_strips.parse_times(value)

    def test_motion_score_is_mean_adjacent_frame_difference_in_tile(self):
        frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(10)]
        for frame_index, frame in enumerate(frames):
            frame[1:3, 1:3] = frame_index * 10

        score = dump_tile_strips.compute_motion_score(
            frames,
            {"x1": 1, "y1": 1, "x2": 3, "y2": 3},
        )

        self.assertEqual(score, 10.0)

    def test_dump_saves_frame_strip_and_tile_report(self):
        class FakeCapture:
            def __init__(self, _video_path):
                self.timestamp_ms = 0.0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FPS:
                    return 10.0
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return 100.0
                return 0.0

            def set(self, _prop, value):
                self.timestamp_ms = value
                return True

            def read(self):
                frame = np.zeros((20, 20, 3), dtype=np.uint8)
                frame[0:19, 0:10] = int(self.timestamp_ms / (2000 / 9)) % 255
                return True, frame

            def release(self):
                self.released = True

        tile = {
            "x1": 0,
            "y1": 0,
            "x2": 10,
            "y2": 19,
            "width": 10,
            "height": 19,
        }
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        ) as temporary_dir:
            root = Path(temporary_dir)
            video_path = root / "input.mp4"
            video_path.touch()
            diagnostics_dir = root / "diagnostics"
            capture = FakeCapture(video_path)
            with (
                patch.object(dump_tile_strips.cv2, "VideoCapture", return_value=capture),
                patch.object(dump_tile_strips.mapping, "detect_tiles", return_value=[tile]),
                patch.object(
                    dump_tile_strips.mapping,
                    "crop_participant_label",
                    return_value=np.zeros((4, 10, 3), dtype=np.uint8),
                ) as cropper,
                patch.object(
                    dump_tile_strips.mapping,
                    "ocr_one_tile",
                    return_value=("Alice Smith", 0.95),
                ),
            ):
                dump_tile_strips.dump_tile_strips(
                    video_path,
                    [0],
                    diagnostics_dir,
                    ocr=object(),
                )
            patched_crop = cropper.call_args[0]

            time_dir = diagnostics_dir / "t0"
            self.assertTrue((time_dir / "full_frame.jpg").is_file())
            self.assertTrue((time_dir / "tile_00_name_strip.jpg").is_file())
            report = json.loads((time_dir / "tile_report.json").read_text(encoding="utf-8"))
            self.assertEqual(
                report["tiles"],
                [{
                    "tile_index": 0,
                    "name": "Alice Smith",
                    "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 19},
                    "area": 190,
                    "motion_score": 1.0,
                }],
            )
            self.assertEqual(patched_crop[1]["y2"], 20)
            self.assertEqual(patched_crop[1]["height"], 20)
            self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
