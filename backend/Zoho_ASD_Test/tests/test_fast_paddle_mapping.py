import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import identify_speaker_names
from diarization import run_fast_paddle_names as mapper
from diarization.run_fast_paddle_names import (
    _tile_grid_positions,
    _tile_layout_signature,
    _speaker_tiles_for_layout,
    _face_inferred_gallery_tiles,
    _cached_ocr_result,
    _confirmed_ocr_name,
    read_frame_at_index,
    assign_intervals,
    _reusable_snapshot_tile_label,
    select_layout_snapshot,
)


class FastPaddleMappingTests(unittest.TestCase):
    def test_easyocr_requires_an_explicit_backend_specific_cutoff(self):
        self.assertIsNone(
            _confirmed_ocr_name("Ken Morris", 0.99, "easyocr", None)
        )
        self.assertEqual(
            _confirmed_ocr_name("Ken Morris", 0.99, "easyocr", 0.95),
            "Ken Morris",
        )
        self.assertIsNone(
            _confirmed_ocr_name("Ken Morris", 0.66, "easyocr", 0.95)
        )

    def test_paddle_ocr_keeps_its_existing_cutoff(self):
        self.assertIsNone(
            _confirmed_ocr_name("Ken Morris", 0.79, "paddle", None)
        )
        self.assertEqual(
            _confirmed_ocr_name("Ken Morris", 0.80, "paddle", None),
            "Ken Morris",
        )

    def test_non_finite_ocr_scores_never_confirm_a_name(self):
        self.assertIsNone(
            _confirmed_ocr_name("Ken Morris", float("nan"), "paddle", None)
        )
        self.assertIsNone(
            _confirmed_ocr_name("Ken Morris", float("inf"), "easyocr", 0.5)
        )

    def test_reads_prediction_frames_sequentially(self):
        class Capture:
            def __init__(self):
                self.frame_number = -1
                self.read_count = 0

            def read(self):
                self.frame_number += 1
                self.read_count += 1
                return True, self.frame_number

        capture = Capture()
        frame, current = read_frame_at_index(capture, 2, -1)
        next_frame, current = read_frame_at_index(capture, 5, current)

        self.assertEqual(frame, 2)
        self.assertEqual(next_frame, 5)
        self.assertEqual(current, 5)
        self.assertEqual(capture.read_count, 6)

    def test_exact_label_crop_reuses_ocr_result(self):
        cache = {}
        calls = []

        def recognize(crop):
            calls.append(crop.copy())
            return "Alice Example", 0.94

        first_crop = np.zeros((8, 12, 3), dtype=np.uint8)
        first_result, first_cache_hit = _cached_ocr_result(
            first_crop,
            cache,
            recognize,
        )
        repeated_result, repeated_cache_hit = _cached_ocr_result(
            first_crop.copy(),
            cache,
            recognize,
        )

        self.assertEqual(first_result, ("Alice Example", 0.94))
        self.assertEqual(repeated_result, first_result)
        self.assertFalse(first_cache_hit)
        self.assertTrue(repeated_cache_hit)
        self.assertEqual(len(calls), 1)

        changed_crop = first_crop.copy()
        changed_crop[0, 0, 0] = 1
        _, changed_cache_hit = _cached_ocr_result(
            changed_crop,
            cache,
            recognize,
        )
        self.assertFalse(changed_cache_hit)
        self.assertEqual(len(calls), 2)

    def test_preserves_talknet_raw_score_in_named_interval(self):
        segments = [{
            "track_id": 7,
            "start_seconds": 1.0,
            "end_seconds": 2.0,
            "mean_raw_score": 1.25,
            "max_raw_score": 2.5,
            "raw_score_available": True,
            "raw_score_semantics": (
                "TalkNet ensemble score; existing classifier uses "
                "speaking=true for scores >= 0."
            ),
        }]
        identified, unresolved = assign_intervals(
            segments,
            {0: 0},
            [{"speaker_name": "Alice Example", "ocr_confidence": 0.95}],
            set(),
            end_seconds=60.0,
        )

        self.assertEqual(unresolved, [])
        self.assertEqual(identified[0]["speaker_name"], "Alice Example")
        self.assertEqual(identified[0]["mean_raw_score"], 1.25)
        self.assertEqual(identified[0]["max_raw_score"], 2.5)
        self.assertTrue(identified[0]["raw_score_available"])

    def test_preserves_face_track_to_tile_association(self):
        tile_box = {"x1": 10, "y1": 20, "x2": 110, "y2": 120}
        identified, unresolved = assign_intervals(
            [{
                "track_id": 7,
                "start_seconds": 1.0,
                "end_seconds": 2.0,
            }],
            {0: 0},
            [{
                "tile_index": 1,
                "tile_box": tile_box,
                "timestamp_seconds": 1.5,
                "speaker_name": "Alice Example",
                "ocr_confidence": 0.95,
            }],
            set(),
            end_seconds=60.0,
        )

        self.assertEqual(unresolved, [])
        self.assertEqual(identified[0]["track_id"], 7)
        self.assertEqual(identified[0]["speaker_name"], "Alice Example")
        self.assertEqual(identified[0]["tile_label_index"], 0)
        self.assertEqual(identified[0]["tile_index"], 1)
        self.assertEqual(identified[0]["tile_box"], tile_box)
        self.assertEqual(identified[0]["tile_observed_at_seconds"], 1.5)

    def test_dot_separated_zoom_name_is_normalized_as_a_person_name(self):
        self.assertEqual(
            identify_speaker_names.normalize_text("jason.dawson"),
            "Jason Dawson",
        )
        self.assertTrue(identify_speaker_names.plausible_name("jason.dawson"))

    def test_screen_share_full_frame_uses_the_unambiguous_active_pip_face(self):
        frame_shape = (720, 1280, 3)
        full_frame = [{
            "x1": 0,
            "y1": 0,
            "x2": 1280,
            "y2": 691,
            "width": 1280,
            "height": 691,
        }]
        faces = [{
            "x1": 1151,
            "y1": 34,
            "x2": 1224,
            "y2": 107,
            "speaking": True,
        }]

        tiles = _speaker_tiles_for_layout(full_frame, frame_shape, faces)

        self.assertEqual(len(tiles), 1)
        self.assertEqual(
            tuple(tiles[0][key] for key in ("x1", "y1", "x2", "y2")),
            (1042, 0, 1279, 125),
        )

    def test_screen_sized_slide_without_one_active_pip_face_stays_unresolved(self):
        full_frame = [{
            "x1": 0,
            "y1": 0,
            "x2": 1280,
            "y2": 691,
            "width": 1280,
            "height": 691,
        }]

        self.assertEqual(
            _speaker_tiles_for_layout(full_frame, (720, 1280, 3), []),
            [],
        )

    def test_large_inset_slide_uses_the_active_pip_face_instead(self):
        slide_tile = [{
            "x1": 73,
            "y1": 66,
            "x2": 1134,
            "y2": 669,
            "width": 1061,
            "height": 603,
        }]
        faces = [{
            "x1": 1152,
            "y1": 31,
            "x2": 1223,
            "y2": 102,
            "speaking": True,
        }]

        tiles = _speaker_tiles_for_layout(
            slide_tile,
            (720, 1280, 3),
            faces,
        )

        self.assertEqual(len(tiles), 1)
        self.assertLess(tiles[0]["x1"], faces[0]["x1"])
        self.assertGreaterEqual(tiles[0]["x2"], faces[0]["x2"])

    def test_gallery_layout_keeps_all_detected_tiles(self):
        gallery = [
            {"x1": 0, "y1": 0, "x2": 640, "y2": 360},
            {"x1": 640, "y1": 0, "x2": 1280, "y2": 360},
        ]

        self.assertEqual(
            _speaker_tiles_for_layout(gallery, (720, 1280, 3), []),
            gallery,
        )

    def test_infers_gallery_grid_when_tile_detector_returns_full_frame(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[93:627, 8:1272] = 40
        faces = []
        for center_y, columns in (
            (150, (160, 480, 800, 1120)),
            (330, (160, 480, 800, 1120)),
            (510, (640, 960)),
        ):
            for center_x in columns:
                faces.append({
                    "x1": center_x - 20,
                    "y1": center_y - 20,
                    "x2": center_x + 20,
                    "y2": center_y + 20,
                })

        tiles = _face_inferred_gallery_tiles(frame, faces)

        self.assertIsNotNone(tiles)
        self.assertEqual(len(tiles), 12)
        self.assertEqual(
            (tiles[1]["x1"], tiles[1]["y1"]),
            (324, 93),
        )
        self.assertEqual(
            (tiles[1]["x2"], tiles[1]["y2"]),
            (640, 271),
        )
        self.assertTrue(
            tiles[1]["x1"] <= 480 < tiles[1]["x2"]
            and tiles[1]["y1"] <= 150 < tiles[1]["y2"]
        )

    def test_does_not_infer_gallery_from_single_picture_in_picture_face(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        face = {
            "x1": 1152,
            "y1": 31,
            "x2": 1223,
            "y2": 102,
        }

        self.assertIsNone(_face_inferred_gallery_tiles(frame, [face]))

    def test_grid_positions_support_vertical_and_horizontal_tile_layouts(self):
        vertical_tiles = [
            {"x1": 0, "y1": 0, "x2": 300, "y2": 360},
            {"x1": 300, "y1": 0, "x2": 600, "y2": 360},
            {"x1": 600, "y1": 0, "x2": 900, "y2": 360},
        ]
        horizontal_tiles = [
            {"x1": 0, "y1": 0, "x2": 900, "y2": 300},
            {"x1": 0, "y1": 300, "x2": 900, "y2": 600},
            {"x1": 0, "y1": 600, "x2": 900, "y2": 900},
        ]

        self.assertEqual(
            _tile_grid_positions(vertical_tiles),
            {0: (0, 0), 1: (0, 1), 2: (0, 2)},
        )
        self.assertEqual(
            _tile_grid_positions(horizontal_tiles),
            {0: (0, 0), 1: (1, 0), 2: (2, 0)},
        )
        self.assertNotEqual(
            _tile_layout_signature(vertical_tiles, (900, 900, 3)),
            _tile_layout_signature(horizontal_tiles, (900, 900, 3)),
        )

    def test_selects_layout_observed_before_speaker_prediction(self):
        first_layout = {
            "window_index": 0,
            "timestamp": 1.0,
            "layout_signature": "horizontal",
            "label_offset": 0,
        }
        changed_layout = {
            "window_index": 0,
            "timestamp": 2.0,
            "layout_signature": "vertical",
            "label_offset": 3,
        }

        selected = select_layout_snapshot(
            [first_layout, changed_layout],
            window_index=0,
            timestamp=2.25,
        )

        self.assertIs(selected, changed_layout)

    def test_reuses_label_only_for_recent_exact_tile_geometry(self):
        tile = {"x1": 10, "y1": 20, "x2": 110, "y2": 120}
        snapshot = {
            "window_index": 0,
            "timestamp": 1.0,
            "tiles": [tile],
            "label_offset": 0,
        }
        labels = [{
            "tile_index": 0,
            "speaker_name": "Alice Example",
            "ocr_confidence": 0.95,
            "timestamp_seconds": 1.0,
        }]

        self.assertEqual(
            _reusable_snapshot_tile_label(
                snapshot,
                window_index=0,
                timestamp=1.25,
                tile_index=0,
                tile=tile,
                tile_labels=labels,
            ),
            labels[0],
        )
        self.assertIsNone(
            _reusable_snapshot_tile_label(
                snapshot,
                window_index=0,
                timestamp=1.25,
                tile_index=0,
                tile={**tile, "x1": 11},
                tile_labels=labels,
            )
        )
        self.assertIsNone(
            _reusable_snapshot_tile_label(
                snapshot,
                window_index=0,
                timestamp=1.6,
                tile_index=0,
                tile=tile,
                tile_labels=labels,
            )
        )

    def test_empty_talknet_intervals_skip_frame_ocr(self):
        class FakeCapture:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FPS:
                    return 15.0
                return 0.0

            def release(self):
                return None

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            video_path = temporary_path / "video.mp4"
            video_path.write_bytes(b"")
            predictions_path = temporary_path / "predictions.json"
            timestamps_path = temporary_path / "timestamps.json"
            output_path = temporary_path / "output.json"
            predictions_path.write_text(
                json.dumps({
                    "video": str(video_path),
                    "source_fps": 15.0,
                    "end_seconds": 3.0,
                    "speech_windows": [{
                        "start_seconds": 1.0,
                        "end_seconds": 2.0,
                    }],
                    "frames": [],
                }),
                encoding="utf-8",
            )
            timestamps_path.write_text("[]", encoding="utf-8")

            with (
                patch.object(mapper.cv2, "VideoCapture", return_value=FakeCapture()),
                patch.object(
                    identify_speaker_names,
                    "initialize_ocr",
                ) as initialize_ocr,
            ):
                result = mapper.generate(
                    3.0,
                    video_path=video_path,
                    predictions_path=predictions_path,
                    timestamps_path=timestamps_path,
                    output_path=output_path,
                )
            written = json.loads(output_path.read_text(encoding="utf-8"))

        initialize_ocr.assert_not_called()
        self.assertEqual(result["tile_labels"], [])
        self.assertEqual(result["processing_stats"]["layout_samples"], 0)
        self.assertEqual(written["speaker_intervals"], [])

    def test_frame_mapping_reuses_recent_sampled_ocr_for_matching_tile(self):
        class FakeCapture:
            def __init__(self):
                self.frame = np.zeros((100, 100, 3), dtype=np.uint8)

            def isOpened(self):
                return True

            def get(self, prop):
                return 15.0 if prop == cv2.CAP_PROP_FPS else 0.0

            def set(self, prop, value):
                return True

            def read(self):
                return True, self.frame.copy()

            def release(self):
                return None

        tiles = [
            {"x1": 0, "y1": 0, "x2": 50, "y2": 100},
            {"x1": 50, "y1": 0, "x2": 100, "y2": 100},
        ]
        face = {
            "track_id": 7,
            "speaking": True,
            "raw_score": 1.2,
            "x1": 10,
            "y1": 10,
            "x2": 30,
            "y2": 30,
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            video_path = temporary_path / "video.mp4"
            video_path.write_bytes(b"")
            predictions_path = temporary_path / "predictions.json"
            timestamps_path = temporary_path / "timestamps.json"
            output_path = temporary_path / "output.json"
            predictions_path.write_text(
                json.dumps({
                    "video": str(video_path),
                    "source_fps": 15.0,
                    "end_seconds": 2.0,
                    "speech_windows": [{
                        "start_seconds": 1.0,
                        "end_seconds": 2.0,
                    }],
                    "frames": [{
                        "frame_number": 15,
                        "timestamp_seconds": 1.0,
                        "faces": [face],
                    }],
                }),
                encoding="utf-8",
            )
            timestamps_path.write_text(
                json.dumps([{
                    "track_id": "7",
                    "start_seconds": 1.0,
                    "end_seconds": 1.1,
                }]),
                encoding="utf-8",
            )
            crop_count = 0

            def crop_label(frame, tile):
                nonlocal crop_count
                crop_count += 1
                crop = np.zeros((8, 12, 3), dtype=np.uint8)
                if crop_count == 3:
                    crop[0, 0, 0] = 1
                return crop

            with (
                patch.object(mapper.cv2, "VideoCapture", return_value=FakeCapture()),
                patch.object(identify_speaker_names, "detect_tiles", return_value=tiles),
                patch.object(
                    identify_speaker_names,
                    "crop_participant_label",
                    side_effect=crop_label,
                ),
                patch.object(
                    identify_speaker_names,
                    "initialize_ocr",
                    return_value=object(),
                ),
                patch.object(
                    identify_speaker_names,
                    "ocr_one_tile",
                    return_value=("Alice Example", 0.95),
                ) as ocr_one_tile,
            ):
                result = mapper.generate(
                    2.0,
                    video_path=video_path,
                    predictions_path=predictions_path,
                    timestamps_path=timestamps_path,
                    output_path=output_path,
                )

        self.assertEqual(crop_count, 2)
        self.assertEqual(ocr_one_tile.call_count, 1)
        self.assertEqual(result["processing_stats"]["layout_label_reuses"], 1)
        self.assertEqual(
            result["track_tile_observations"][0]["speaker_name"],
            "Alice Example",
        )
        self.assertEqual(
            result["track_tile_observations"][0]["tile_observed_at_seconds"],
            1.0,
        )

    def test_preserves_track_intervals_and_keeps_ambiguous_names_unresolved(self):
        segments = [
            {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0},
            {"track_id": 8, "start_seconds": 2.0, "end_seconds": 3.0},
        ]
        tile_labels = [
            {
                "speaker_name": "Alice Smith",
                "ocr_confidence": 0.96,
            },
        ]

        identified, unresolved = assign_intervals(
            segments,
            {0: 0, 1: 0},
            tile_labels,
            {1},
            end_seconds=60.0,
        )

        self.assertEqual(
            identified,
            [{
                "speaker_name": "Alice Smith",
                "track_id": 7,
                "start": 1.0,
                "end": 2.0,
                "start_time": "00:00:01.000",
                "end_time": "00:00:02.000",
                "identity_confidence": 0.96,
                "tile_label_index": 0,
                "tile_index": None,
                "tile_box": None,
                "tile_observed_at_seconds": None,
            }],
        )
        self.assertEqual(
            unresolved,
            [{
                "track_id": 8,
                "start": 2.0,
                "end": 3.0,
                "start_time": "00:00:02.000",
                "end_time": "00:00:03.000",
                "reason": (
                    "No confident name-to-tile match was available for this interval."
                ),
            }],
        )

    def test_resolves_truncated_tile_name_only_to_unique_full_name(self):
        segments = [
            {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0},
            {"track_id": 8, "start_seconds": 2.0, "end_seconds": 3.0},
            {"track_id": 9, "start_seconds": 3.0, "end_seconds": 4.0},
        ]
        tile_labels = [
            {"speaker_name": "Hanook Arek...", "ocr_confidence": 0.99},
            {"speaker_name": "Hanook Arekanti", "ocr_confidence": 0.98},
            {"speaker_name": "Hanook Are...", "ocr_confidence": 0.99},
            {"speaker_name": "Hanook Arekanti", "ocr_confidence": 0.98},
            {"speaker_name": "Hanook Aref", "ocr_confidence": 0.98},
        ]

        identified, unresolved = assign_intervals(
            segments,
            {0: 0, 1: 2, 2: 2},
            tile_labels,
            set(),
            end_seconds=60.0,
        )

        self.assertEqual([item["speaker_name"] for item in identified], ["Hanook Arekanti"])
        self.assertEqual(
            [item["track_id"] for item in unresolved],
            [8, 9],
        )


if __name__ == "__main__":
    unittest.main()
