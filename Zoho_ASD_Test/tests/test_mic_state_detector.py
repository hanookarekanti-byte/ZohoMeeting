import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from diarization import mic_state_detector as detector


class FakeCapture:
    def __init__(self, _path, change_at=2.0):
        self.timestamp = 0.0
        self.change_at = change_at
        self.read_times = []
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 10.0
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 3000.0
        return 0.0

    def set(self, _prop, value):
        self.timestamp = value / 1000
        return True

    def read(self):
        self.read_times.append(self.timestamp)
        level = 30 if self.timestamp < self.change_at else 100
        frame = np.full((100, 120, 3), level, dtype=np.uint8)
        return True, frame

    def release(self):
        self.released = True


class MicStateDetectorTests(unittest.TestCase):
    @staticmethod
    def make_icon_crop(
        *,
        mic_icon: bool,
        camera_icon: bool,
        busy_background: bool = False,
    ):
        height, width = 100, 330
        if busy_background:
            rng = np.random.default_rng(42)
            crop = rng.integers(30, 230, (height, width, 3), dtype=np.uint8)
        else:
            crop = np.zeros((height, width, 3), dtype=np.uint8)
        text_box = (10, 20, 110, 68)
        mic_template, camera_template = detector._load_icon_templates()
        if mic_icon:
            mic = cv2.resize(mic_template, (38, 48))
            crop[20:68, 141:179] = cv2.cvtColor(mic, cv2.COLOR_GRAY2BGR)
        if camera_icon:
            camera = cv2.resize(camera_template, (45, 48))
            crop[20:68, 220:265] = cv2.cvtColor(camera, cv2.COLOR_GRAY2BGR)
        return crop, text_box

    @staticmethod
    def verify_three_frames(crop, text_box, *, validated=True):
        found = detector.classify_icon_slots(
            crop,
            text_box,
            validated=validated,
        )
        samples = []
        for timestamp in (0.0, 0.5, 1.0):
            samples.append({
                "window_index": 0,
                "tiles": [{
                    "timestamp": timestamp,
                    "position": (0, 0),
                    "layout_id": "gallery",
                    "mic_icon_found": found[0],
                    "camera_icon_found": found[1],
                    "mic_icon_score": found[2],
                    "camera_icon_score": found[3],
                    "mic_on": None,
                    "camera_on": None,
                    "mic_confidence": 0.0,
                    "camera_confidence": 0.0,
                    "validated": validated,
                }],
            })
        detector._verify_icon_states(samples, 0.5)
        return samples[1]["tiles"][0], found

    def test_slash_mic_and_camera_off_icons_classify_both_off(self):
        crop, text_box = self.make_icon_crop(mic_icon=True, camera_icon=True)

        tile, _ = self.verify_three_frames(crop, text_box)

        self.assertFalse(tile["mic_on"])
        self.assertFalse(tile["camera_on"])

    def test_absent_mic_and_present_camera_icon_classify_mic_on_camera_off(self):
        crop, text_box = self.make_icon_crop(mic_icon=False, camera_icon=True)

        tile, _ = self.verify_three_frames(crop, text_box)

        self.assertTrue(tile["mic_on"])
        self.assertFalse(tile["camera_on"])

    def test_no_icons_classify_both_on_for_a_validated_tile(self):
        crop, text_box = self.make_icon_crop(mic_icon=False, camera_icon=False)

        tile, _ = self.verify_three_frames(crop, text_box)

        self.assertTrue(tile["mic_on"])
        self.assertTrue(tile["camera_on"])

    def test_tile_without_a_readable_name_strip_stays_unknown(self):
        crop = np.full((100, 330, 3), 220, dtype=np.uint8)
        self.assertFalse(detector._has_name_strip(crop))

        tile, _ = self.verify_three_frames(crop, None, validated=False)

        self.assertIsNone(tile["mic_on"])
        self.assertIsNone(tile["camera_on"])
        self.assertFalse(tile["validated"])

    def test_busy_camera_background_does_not_match_icon_templates(self):
        crop, text_box = self.make_icon_crop(
            mic_icon=False,
            camera_icon=False,
            busy_background=True,
        )

        tile, found = self.verify_three_frames(crop, text_box)

        self.assertEqual(found[:2], (False, False))
        self.assertTrue(tile["mic_on"])
        self.assertTrue(tile["camera_on"])

    def test_icon_detection_is_consistent_at_different_tile_sizes(self):
        crop, text_box = self.make_icon_crop(mic_icon=True, camera_icon=True)
        results = []
        for scale in (0.7, 1.0, 1.3):
            resized = cv2.resize(
                crop,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
            resized_box = tuple(round(value * scale) for value in text_box)
            found = detector.classify_icon_slots(
                resized,
                resized_box,
                validated=True,
            )
            results.append(found[:2])

        self.assertEqual(results, [(True, True)] * 3)

    def test_icon_slots_match_small_tesseract_name_labels(self):
        crop = np.zeros((24, 180, 3), dtype=np.uint8)
        text_box = (5, 6, 83, 17)
        mic_template, camera_template = detector._load_icon_templates()
        mic = cv2.resize(mic_template, (12, 16))
        camera = cv2.resize(camera_template, (15, 16))
        crop[4:20, 95:107] = cv2.cvtColor(mic, cv2.COLOR_GRAY2BGR)
        crop[4:20, 121:136] = cv2.cvtColor(camera, cv2.COLOR_GRAY2BGR)

        found = detector.classify_icon_slots(
            crop,
            text_box,
            validated=True,
        )

        self.assertEqual(found[:2], (True, True))

    def test_camera_off_icon_is_found_when_unmuted_mic_icon_is_absent(self):
        crop = np.zeros((24, 180, 3), dtype=np.uint8)
        text_box = (5, 6, 83, 17)
        _, camera_template = detector._load_icon_templates()
        camera = cv2.resize(camera_template, (15, 16))
        crop[4:20, 95:110] = cv2.cvtColor(camera, cv2.COLOR_GRAY2BGR)

        found = detector.classify_icon_slots(
            crop,
            text_box,
            validated=True,
        )

        self.assertEqual(found[:2], (False, True))

    def test_verifies_named_tile_states_across_layout_signature_changes(self):
        samples = [
            {
                "window_index": 0,
                "tiles": [{
                    "name": "Alice Smith",
                    "name_unresolved": False,
                    "layout_id": f"layout-{index}",
                    "position": (0, index),
                    "timestamp": timestamp,
                    "mic_icon_found": True,
                    "camera_icon_found": False,
                    "mic_icon_score": 0.94,
                    "camera_icon_score": 0.12,
                }],
            }
            for index, timestamp in enumerate((0.0, 0.5, 1.0))
        ]

        detector._verify_icon_states(samples, 0.5)

        for sample in samples:
            tile = sample["tiles"][0]
            self.assertFalse(tile["mic_on"])
            self.assertTrue(tile["camera_on"])
            self.assertGreater(tile["mic_confidence"], 0.7)

    def test_icon_states_follow_participant_names_when_tiles_move(self):
        samples = []
        positions = [
            {"Alice Example": (0, 0), "Bob Example": (0, 1)},
            {"Alice Example": (0, 1), "Bob Example": (0, 0)},
            {"Alice Example": (1, 0), "Bob Example": (1, 1)},
        ]
        for index, timestamp in enumerate((0.0, 0.5, 1.0)):
            tiles = []
            for name in ("Alice Example", "Bob Example"):
                tiles.append({
                    "raw_name": name,
                    "ocr_confidence": 0.95,
                    "position": positions[index][name],
                    "timestamp": timestamp,
                    "mic_icon_found": name == "Alice Example",
                    "camera_icon_found": name == "Alice Example",
                    "mic_icon_score": 0.94 if name == "Alice Example" else 0.1,
                    "camera_icon_score": (
                        0.94 if name == "Alice Example" else 0.1
                    ),
                })
            samples.append({
                "timestamp": timestamp,
                "window_index": 0,
                "layout_signature": ("meeting-grid",),
                "tiles": tiles,
            })

        detector.resolve_names(samples)
        detector._verify_icon_states(samples, 0.5)

        by_name = {
            tile["name"]: tile
            for sample in samples
            for tile in sample["tiles"]
        }
        self.assertFalse(by_name["Alice Example"]["mic_on"])
        self.assertFalse(by_name["Alice Example"]["camera_on"])
        self.assertTrue(by_name["Bob Example"]["mic_on"])
        self.assertTrue(by_name["Bob Example"]["camera_on"])

    def test_microphone_and_camera_icon_agreement_are_independent(self):
        samples = []
        for timestamp, camera_icon_found, camera_icon_score in (
            (0.0, True, 0.9),
            (0.5, True, 0.9),
            (1.0, False, 0.2),
        ):
            samples.append({
                "timestamp": timestamp,
                "window_index": 0,
                "tiles": [{
                    "name": "Alice Example",
                    "name_unresolved": False,
                    "layout_id": "grid",
                    "position": (0, 0),
                    "timestamp": timestamp,
                    "mic_icon_found": False,
                    "camera_icon_found": camera_icon_found,
                    "mic_icon_score": 0.3679,
                    "camera_icon_score": camera_icon_score,
                }],
            })

        detector._verify_icon_states(samples, 0.5)

        tile = samples[1]["tiles"][0]
        self.assertTrue(tile["mic_on"])
        self.assertFalse(tile["camera_on"])
        self.assertEqual(tile["mic_icon_agreement"], 1.0)
        self.assertEqual(tile["mic_icon_samples"], 3)
        self.assertAlmostEqual(tile["camera_icon_agreement"], 2 / 3)
        self.assertEqual(tile["camera_icon_samples"], 3)
        self.assertTrue(tile["icon_disagreement"])

    def test_infers_tile_bounds_from_name_label_positions(self):
        participants = [
            {"line": detector.OCRLine("Rohan Thite", 0.9, (9, 516, 87, 527))},
            {"line": detector.OCRLine("Benjamin Piscoya", 0.9, (9, 877, 123, 891))},
            {"line": detector.OCRLine("Preetha Sivanandam", 0.9, (489, 876, 625, 887))},
            {"line": detector.OCRLine("Jo", 0.9, (1446, 694, 1484, 710))},
        ]

        detector._infer_label_tile_boxes(participants, (1080, 1920, 3))

        boxes = [participant["tile"] for participant in participants]
        self.assertEqual(
            [(box["x1"], box["x2"]) for box in boxes],
            [(1, 481), (1, 481), (481, 1438), (1438, 1920)],
        )
        self.assertAlmostEqual(boxes[0]["height"], 361, delta=2)
        self.assertAlmostEqual(boxes[2]["height"], 722, delta=3)
        self.assertAlmostEqual(boxes[3]["height"], 361, delta=2)

    def test_discards_dense_shared_screen_text_but_keeps_participant_tile_lines(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        detected_tiles = [
            {"x1": 0, "y1": 0, "x2": 100, "y2": 100},
            {"x1": 100, "y1": 0, "x2": 200, "y2": 100},
        ]
        screen_lines = [
            detector.OCRLine(
                f"import item{index}",
                0.9,
                (5, 5 + index * 6, 40, 10 + index * 6),
            )
            for index in range(12)
        ]
        participant_lines = [
            detector.OCRLine(
                name,
                0.9,
                (120, 10 + index * 15, 180, 18 + index * 15),
            )
            for index, name in enumerate(
                ("Alice Example", "Bob Example", "Carol Example")
            )
        ]

        with patch.object(
            detector.mapping,
            "detect_tiles",
            return_value=detected_tiles,
        ):
            filtered = detector._filter_shared_screen_lines(
                frame,
                screen_lines + participant_lines,
            )

        self.assertEqual(filtered, participant_lines)

    def test_keeps_lines_when_detected_tiles_are_not_text_dense(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        lines = [
            detector.OCRLine("Alice Example", 0.9, (10, 10, 60, 20)),
            detector.OCRLine("Bob Example", 0.9, (110, 10, 160, 20)),
        ]

        with patch.object(
            detector.mapping,
            "detect_tiles",
            return_value=[
                {"x1": 0, "y1": 0, "x2": 100, "y2": 100},
                {"x1": 100, "y1": 0, "x2": 200, "y2": 100},
            ],
        ):
            filtered = detector._filter_shared_screen_lines(frame, lines)

        self.assertEqual(filtered, lines)

    def test_keeps_low_confidence_label_when_first_word_has_icon_evidence(self):
        lines = [
            detector.OCRLine("Rohan Thite", 0.9, (9, 516, 87, 527)),
            detector.OCRLine("Benjamin Piscoya", 0.9, (9, 877, 123, 891)),
            detector.OCRLine("Preetha Sivanandam", 0.9, (489, 876, 625, 887)),
            detector.OCRLine(
                "ok Oe",
                0.37,
                (1446, 691, 1570, 717),
                word_boxes=((1446, 694, 1484, 710), (1504, 691, 1570, 717)),
            ),
        ]

        class FakeOCR:
            def read_lines(self, _frame):
                return lines

        def classify(_crop, text_box, *, validated):
            self.assertTrue(validated)
            if text_box == (4, 4, 128, 30):
                return False, False, 0.27, 0.29
            if text_box == (4, 4, 42, 20):
                return False, True, 0.38, 0.83
            return False, False, 0.1, 0.1

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch.object(detector, "classify_icon_slots", side_effect=classify):
            participants = detector._read_tesseract_participants(frame, FakeOCR())

        self.assertEqual(len(participants), 4)
        unresolved = next(
            participant
            for participant in participants
            if participant["line"].text == "ok Oe"
        )
        self.assertIsNone(unresolved["name"])
        self.assertTrue(unresolved["camera_icon_found"])
        self.assertEqual(unresolved["text_box"], (4, 4, 42, 20))
        self.assertEqual(unresolved["tile"]["x1"], 1438)
        self.assertEqual(unresolved["tile"]["x2"], 1920)

    def test_trims_a_spaced_icon_token_from_a_plausible_name(self):
        line = detector.OCRLine(
            "Victor Rezende Dutra (Ww",
            0.705,
            (7, 1054, 205, 1069),
            word_boxes=(
                (7, 1057, 44, 1067),
                (51, 1056, 106, 1067),
                (113, 1057, 148, 1067),
                (188, 1054, 205, 1069),
            ),
            word_texts=("Victor", "Rezende", "Dutra", "(Ww"),
            word_confidences=(0.93, 0.93, 0.26, 0.0),
        )

        cleaned = detector._trim_trailing_icon_words(line)

        self.assertEqual(cleaned.text, "Victor Rezende Dutra")
        self.assertEqual(cleaned.box, (7, 1056, 148, 1067))
        self.assertEqual(cleaned.word_texts, ("Victor", "Rezende", "Dutra"))
        self.assertAlmostEqual(cleaned.confidence, (0.93 + 0.93 + 0.26) / 3)

    def test_trims_an_icon_token_inside_the_ocr_text_box(self):
        line = detector.OCRLine(
            "Hanook Arekanti (So",
            0.798,
            (489, 874, 626, 889),
            word_boxes=(
                (489, 876, 537, 887),
                (541, 876, 595, 887),
                (609, 874, 626, 889),
            ),
            word_texts=("Hanook", "Arekanti", "(So"),
            word_confidences=(0.927, 0.930, 0.538),
        )

        class FakeOCR:
            def read_lines(self, _frame):
                return [line]

        def classify(_crop, text_box, *, validated):
            self.assertTrue(validated)
            if text_box == (4, 4, 110, 15):
                return False, True, 0.379, 0.833
            return False, False, 0.0, 0.0

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch.object(detector, "classify_icon_slots", side_effect=classify):
            participants = detector._read_tesseract_participants(frame, FakeOCR())

        self.assertEqual(len(participants), 1)
        self.assertEqual(participants[0]["name"], "Hanook Arekanti")
        self.assertTrue(participants[0]["camera_icon_found"])
        self.assertEqual(participants[0]["camera_icon_score"], 0.833)

    def test_does_not_accept_a_multiword_name_with_a_very_weak_word(self):
        line = detector.OCRLine(
            "Benjamin mre",
            0.536,
            (9, 682, 123, 711),
            word_boxes=((9, 697, 69, 711), (77, 682, 123, 711)),
            word_texts=("Benjamin", "mre"),
            word_confidences=(0.96, 0.10),
        )

        class FakeOCR:
            def read_lines(self, _frame):
                return [line]

        def classify(_crop, _text_box, *, validated):
            self.assertTrue(validated)
            return (False, False, 0.2, 0.2) if calls[0] == 0 else (
                False,
                True,
                0.2,
                0.9,
            )

        calls = [0]

        def classify_with_count(crop, text_box, *, validated):
            result = classify(crop, text_box, validated=validated)
            calls[0] += 1
            return result

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch.object(
            detector,
            "classify_icon_slots",
            side_effect=classify_with_count,
        ):
            participants = detector._read_tesseract_participants(frame, FakeOCR())

        self.assertEqual(len(participants), 1)
        self.assertIsNone(participants[0]["name"])
        self.assertEqual(participants[0]["line"].text, "Benjamin mre")

    def test_extracts_name_box_from_existing_paddle_result_shape(self):
        class FakeOCR:
            def predict(self, input):
                return [{
                    "rec_texts": ["Alice Smith"],
                    "rec_scores": [0.95],
                    "rec_polys": [
                        np.array([[10, 10], [80, 10], [80, 25], [10, 25]])
                    ],
                }]

        result = detector._ocr_name_and_box(
            FakeOCR(),
            np.zeros((50, 100, 3), dtype=np.uint8),
        )

        self.assertEqual(result, ("Alice Smith", 0.95, (10, 10, 80, 25), "Alice Smith"))

    def test_retries_blank_ocr_and_converts_retry_text_box_to_primary_scale(self):
        tile = {
            "x1": 0, "y1": 0, "x2": 100, "y2": 100,
            "width": 100, "height": 100,
        }
        primary_crop = np.zeros((120, 300, 3), dtype=np.uint8)
        with (
            patch.object(
                detector.mapping,
                "crop_participant_label",
                return_value=primary_crop,
            ),
            patch.object(
                detector,
                "_ocr_name_and_box",
                side_effect=[
                    (None, 0.0, None, None),
                    ("Hanook Arekanti", 0.95, (20, 30, 80, 50), "Hanook Arekanti"),
                ],
            ),
        ):
            result = detector._read_tile_label(
                object(),
                np.zeros((100, 100, 3), dtype=np.uint8),
                tile,
            )

        self.assertEqual(result[0], "Hanook Arekanti")
        self.assertEqual(result[2], (38, 50, 110, 74))
        self.assertNotEqual(result[3].shape, primary_crop.shape)

    def test_detects_a_coloured_highlight_border_only_at_the_tile_edge(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        frame[:4, :] = (0, 255, 0)
        tile = {
            "x1": 0, "y1": 0, "x2": 80, "y2": 80,
            "width": 80, "height": 80,
        }

        self.assertTrue(detector.detect_highlight_border(frame, tile))
        frame[:] = 0
        frame[30:50, 30:50] = (0, 255, 0)
        self.assertFalse(detector.detect_highlight_border(frame, tile))

    def test_assigns_column_positions_within_rows(self):
        tiles = [
            {"x1": 50, "y1": 0, "x2": 100, "y2": 50},
            {"x1": 0, "y1": 1, "x2": 50, "y2": 50},
            {"x1": 0, "y1": 55, "x2": 50, "y2": 100},
        ]

        self.assertEqual(
            detector._assign_positions(tiles, frame_height=100),
            [(0, 1), (0, 0), (1, 0)],
        )

    def test_smooths_mic_state_by_three_sample_majority(self):
        samples = [
            {
                "window_index": 0,
                "tiles": [{
                    "name": "Alice Smith",
                    "name_unresolved": False,
                    "layout_id": "gallery",
                    "timestamp": timestamp,
                    "mic_on": state,
                }],
            }
            for timestamp, state in enumerate((False, True, False))
        ]

        detector._smooth_mic_states(samples)

        self.assertEqual(
            [sample["tiles"][0]["smoothed_mic_on"] for sample in samples],
            [False, False, False],
        )

    def test_recovers_blank_names_from_nearby_same_layout_frames(self):
        samples = [
            {
                "timestamp": 10.0,
                "layout_signature": ("gallery",),
                "tiles": [{
                    "position": (0, 0),
                    "raw_name": "Preetha Sivanandam",
                    "ocr_confidence": 0.95,
                }],
            },
            {
                "timestamp": 10.5,
                "layout_signature": ("gallery",),
                "tiles": [{
                    "position": (0, 0),
                    "raw_name": None,
                    "ocr_confidence": 0.0,
                }],
            },
        ]

        detector.resolve_names(samples)

        self.assertEqual(samples[1]["tiles"][0]["name"], "Preetha Sivanandam")
        self.assertFalse(samples[1]["tiles"][0]["name_unresolved"])

    def test_normalizes_truncated_name_to_full_prefix_match(self):
        samples = [
            {
                "timestamp": 1.0,
                "layout_signature": ("first",),
                "tiles": [{
                    "position": (0, 0),
                    "raw_name": "Hanook Are...",
                    "ocr_confidence": 0.8,
                }],
            },
            {
                "timestamp": 2.0,
                "layout_signature": ("second",),
                "tiles": [{
                    "position": (1, 0),
                    "raw_name": "Hanook Arekanti",
                    "ocr_confidence": 0.95,
                }],
            },
        ]

        detector.resolve_names(samples)

        self.assertEqual(
            [sample["tiles"][0]["name"] for sample in samples],
            ["Hanook Arekanti", "Hanook Arekanti"],
        )

    def test_prefers_higher_confidence_name_over_icon_text_suffix(self):
        samples = [
            {
                "timestamp": 1.0,
                "layout_signature": ("first",),
                "tiles": [{
                    "position": (0, 0),
                    "raw_name": "Rohan Thite",
                    "ocr_confidence": 0.91,
                }],
            },
            {
                "timestamp": 2.0,
                "layout_signature": ("second",),
                "tiles": [{
                    "position": (1, 0),
                    "raw_name": "Rohan Thite So",
                    "ocr_confidence": 0.62,
                }],
            },
        ]

        detector.resolve_names(samples)

        self.assertEqual(
            [sample["tiles"][0]["name"] for sample in samples],
            ["Rohan Thite", "Rohan Thite"],
        )

    def test_rechecks_tiles_when_layout_changes_inside_a_window(self):
        class FakeOCR:
            def predict(self, input):
                return []

        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        ) as directory:
            root = Path(directory)
            video = root / "video.mp4"
            diarization_path = root / "diarization.json"
            video.touch()
            diarization_path.write_text(
                json.dumps({
                    "turns": [{
                        "words": [{"start": 1.0, "end": 3.0}],
                    }],
                }),
                encoding="utf-8",
            )
            capture = FakeCapture(video, change_at=2.0)
            tile_a = {
                "x1": 0, "y1": 0, "x2": 60, "y2": 90,
                "width": 60, "height": 90,
            }
            tile_b = {
                "x1": 0, "y1": 0, "x2": 90, "y2": 90,
                "width": 90, "height": 90,
            }
            detected_layouts = []
            ocr_layouts = []

            def detect_tiles(frame):
                tile = tile_a if int(frame[0, 0, 0]) == 30 else tile_b
                detected_layouts.append(tile["width"])
                return [tile]

            def read_label(_ocr, frame, tile):
                ocr_layouts.append(tile["width"])
                return (
                    "Alice Smith" if tile["width"] == 60 else "Bob Jones",
                    0.95,
                    (10, 10, 50, 25),
                    np.zeros((60, 100, 3), dtype=np.uint8),
                )

            with (
                patch.object(detector.cv2, "VideoCapture", return_value=capture),
                patch.object(detector.mapping, "detect_tiles", side_effect=detect_tiles),
                patch.object(
                    detector.mapping,
                    "crop_participant_label",
                    return_value=np.zeros((60, 100, 3), dtype=np.uint8),
                ),
                patch.object(detector, "_read_tile_label", side_effect=read_label),
                patch.object(
                    detector,
                    "classify_icon_slots",
                    return_value=(True, False, 0.93, 0.1),
                ),
                patch.object(detector, "detect_highlight_border", return_value=False),
            ):
                result = detector.process_video(
                    video,
                    diarization_path,
                    root / "timeline.json",
                    fps=2,
                    diagnostics_dir=root / "diagnostics",
                    ocr_engine=FakeOCR(),
                )

            self.assertGreaterEqual(detected_layouts.count(90), 1)
            self.assertIn(60, ocr_layouts)
            self.assertIn(90, ocr_layouts)
            self.assertIn("Alice Smith", result["tiles"])
            self.assertIn("Bob Jones", result["tiles"])
            alice_interval = result["tiles"]["Alice Smith"][0]
            self.assertFalse(alice_interval["mic_on"])
            self.assertTrue(alice_interval["camera_on"])
            self.assertTrue(alice_interval["camera_state_conflict"])
            self.assertTrue(alice_interval["validated"])
            self.assertIsNotNone(alice_interval["mic_icon_score"])
            self.assertIsNotNone(alice_interval["camera_icon_score"])
            self.assertGreater(alice_interval["camera_confidence"], 0.0)
            self.assertIn("motion_camera_on", alice_interval)
            self.assertTrue(
                list((root / "diagnostics" / "low_confidence").glob("*.jpg"))
            )
            self.assertTrue(capture.released)

    def test_does_not_read_before_speech_after_two_minutes(self):
        class FakeOCR:
            def predict(self, input):
                return []

        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        ) as directory:
            root = Path(directory)
            video = root / "video.mp4"
            diarization_path = root / "diarization.json"
            video.touch()
            diarization_path.write_text(
                json.dumps({
                    "duration_seconds": 300.0,
                    "analysis_interval": {
                        "start_seconds": 120.0,
                        "end_seconds": 131.2,
                    },
                    "turns": [{
                        "words": [
                            {"start": 130.0, "end": 131.0},
                            {"start": 150.0, "end": 151.0},
                        ],
                    }],
                }),
                encoding="utf-8",
            )
            capture = FakeCapture(video, change_at=1000)
            tile = {
                "x1": 0, "y1": 0, "x2": 120, "y2": 100,
                "width": 120, "height": 100,
            }
            with (
                patch.object(detector.cv2, "VideoCapture", return_value=capture),
                patch.object(detector.mapping, "detect_tiles", return_value=[tile]),
                patch.object(
                    detector.mapping,
                    "crop_participant_label",
                    return_value=np.zeros((60, 100, 3), dtype=np.uint8),
                ),
                patch.object(
                    detector,
                    "_read_tile_label",
                    return_value=(
                        "Alice Smith",
                        0.95,
                        (10, 10, 50, 25),
                        np.zeros((60, 100, 3), dtype=np.uint8),
                    ),
                ),
                patch.object(
                    detector,
                    "classify_icon_slots",
                    return_value=(False, False, 0.1, 0.1),
                ),
                patch.object(detector, "detect_highlight_border", return_value=False),
            ):
                result = detector.process_video(
                    video,
                    diarization_path,
                    root / "timeline.json",
                    fps=2,
                    max_windows=1,
                    diagnostics_dir=root / "diagnostics",
                    ocr_engine=FakeOCR(),
                )

            self.assertTrue(capture.read_times)
            self.assertGreaterEqual(min(capture.read_times), 129.4)
            self.assertLess(max(capture.read_times), 131.2)
            self.assertEqual(len(result["speech_windows"]), 1)
            self.assertLessEqual(result["speech_windows"][0]["end_seconds"], 131.2)
            self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
