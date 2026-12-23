import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


TALKNET_REPO = (
    Path(__file__).resolve().parents[2]
    / "model"
    / "fast-asd"
    / "talknet"
)
sys.path.insert(0, str(TALKNET_REPO))
TALKNET_USE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TALKNET_USE))
import config as talknet_config
import extract_participant_names

original_cwd = Path.cwd()
try:
    os.chdir(TALKNET_REPO)
    import demoTalkNet
finally:
    os.chdir(original_cwd)


class CapturingWriter:
    def __init__(self):
        self.frames = []

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        pass


class TalkNetOptimizationTests(unittest.TestCase):
    def _track(self, first_frame, last_frame, box):
        frames = np.arange(first_frame, last_frame + 1)
        boxes = np.tile(np.asarray(box, dtype=np.float64), (len(frames), 1))
        return {"frame": frames, "bbox": boxes}

    def test_shared_frame_crop_matches_per_track_crop_and_reads_once(self):
        tracks = [
            self._track(0, 12, [15, 15, 35, 35]),
            self._track(2, 14, [20, 12, 40, 32]),
        ]
        images = [
            np.full((64, 64, 3), frame_index, dtype=np.uint8)
            for frame_index in range(15)
        ]
        frame_paths = [
            "frame_{:06d}.jpg".format(index)
            for index in range(len(images))
        ]
        read_count = {}
        writers = {}

        def fake_read(path):
            frame_index = int(Path(path).stem.split("_")[1])
            read_count[frame_index] = read_count.get(frame_index, 0) + 1
            return images[frame_index].copy()

        def fake_writer(path, *args):
            writer = CapturingWriter()
            writers[path] = writer
            return writer

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(demoTalkNet, "pyframesPath", temp_dir),
                patch.object(demoTalkNet, "pycropPath", temp_dir),
                patch("demoTalkNet.glob.glob", return_value=frame_paths),
                patch.object(demoTalkNet.cv2, "imread", side_effect=fake_read),
                patch.object(
                    demoTalkNet.cv2, "VideoWriter", side_effect=fake_writer
                ),
                patch.object(demoTalkNet.wavfile, "write"),
                patch.object(demoTalkNet.os, "replace"),
            ):
                demoTalkNet.crop_tracks_from_video(
                    tracks,
                    np.zeros(20000, dtype=np.int16),
                    16000,
                )
                optimized_frames = {
                    Path(path).name: writer.frames
                    for path, writer in writers.items()
                }

                writers.clear()
                for track_index, track in enumerate(tracks):
                    demoTalkNet.crop_video_from_frames(
                        track,
                        os.path.join(temp_dir, "baseline_{:05d}".format(track_index)),
                        images,
                        np.zeros(20000, dtype=np.int16),
                        16000,
                    )
                baseline_frames = {
                    Path(path).name: writer.frames
                    for path, writer in writers.items()
                }

        self.assertEqual(len(read_count), len(images))
        self.assertTrue(all(count == 1 for count in read_count.values()))
        for track_index in range(len(tracks)):
            optimized = optimized_frames["{:05d}t.avi".format(track_index)]
            baseline = baseline_frames[
                "baseline_{:05d}t.avi".format(track_index)
            ]
            self.assertEqual(len(optimized), len(baseline))
            for optimized_frame, baseline_frame in zip(optimized, baseline):
                np.testing.assert_array_equal(optimized_frame, baseline_frame)

    def test_participant_ocr_uses_configured_shared_cache_home(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cache_home = Path(temporary_directory) / "shared-paddlex"
            with (
                patch.object(
                    talknet_config,
                    "PADDLE_PDX_CACHE_HOME",
                    cache_home,
                    create=True,
                ),
                patch.dict(
                    sys.modules,
                    {"paddleocr": SimpleNamespace(PaddleOCR=lambda **_: "ocr")},
                ),
                patch.dict(os.environ, {}, clear=False),
                patch.object(
                    extract_participant_names,
                    "_configure_paddle_device",
                ),
            ):
                engine = extract_participant_names._create_ocr_engine()
                configured_cache_home = os.environ["PADDLE_PDX_CACHE_HOME"]

            self.assertEqual(engine, "ocr")
            self.assertTrue(cache_home.is_dir())
            self.assertEqual(
                configured_cache_home,
                str(cache_home),
            )

    def test_participant_ocr_prefers_available_cuda_device(self):
        set_device = unittest.mock.Mock()
        fake_paddle = SimpleNamespace(
            device=SimpleNamespace(
                is_compiled_with_cuda=lambda: True,
                cuda=SimpleNamespace(device_count=lambda: 1),
                set_device=set_device,
            )
        )
        with patch.dict(
            sys.modules,
            {"paddle": fake_paddle},
        ), patch.dict(os.environ, {"ZOHOMEETINGIQ_DEVICE": "auto"}):
            selected = extract_participant_names._configure_paddle_device()

        self.assertEqual(selected, "gpu:0")
        set_device.assert_called_once_with("gpu:0")


if __name__ == "__main__":
    unittest.main()
