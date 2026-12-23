import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import identify_speaker_names as mapping
from identify_speaker_names import (
    FaceObservation,
    FacePosition,
    _parse_tile_ocr,
    easyocr_result_to_text_scores,
    associate_faces_with_labels,
    detect_gallery_tiles,
    detect_picture_in_picture_tile,
    initialize_ocr,
    identify_segment,
    locate_tile,
    ocr_one_tile,
)


class IdentifySpeakerNamesTests(unittest.TestCase):
    def test_easyocr_results_join_same_line_and_keep_lowest_score(self):
        parsed = easyocr_result_to_text_scores([
            (
                [[0, 0], [60, 0], [60, 20], [0, 20]],
                "Cr Susan",
                0.9931,
            ),
            (
                [[62, 1], [110, 1], [110, 19], [62, 19]],
                "ORegan",
                0.9978,
            ),
            (
                [[0, 30], [40, 30], [40, 50], [0, 50]],
                "Mute",
                float("nan"),
            ),
        ])

        self.assertEqual(parsed, [("Cr Susan ORegan", 0.9931)])

    def test_easyocr_tile_reader_does_not_apply_paddle_confidence_cutoff(self):
        reader = Mock()
        reader.readtext.return_value = [
            ([[0, 0], [80, 0], [80, 20], [0, 20]], "Ken Morris", 0.33),
        ]

        result = ocr_one_tile(
            reader,
            np.zeros((30, 100, 3), dtype=np.uint8),
            engine="easyocr",
        )

        self.assertEqual(result, ("Ken Morris", 0.33))
        reader.readtext.assert_called_once()

    def test_easyocr_initialization_requires_and_uses_cuda(self):
        reader = object()
        easyocr_module = SimpleNamespace(Reader=Mock(return_value=reader))
        with (
            patch.object(mapping.torch.cuda, "is_available", return_value=True),
            patch.dict(sys.modules, {"easyocr": easyocr_module}),
        ):
            initialized = initialize_ocr("easyocr")

        self.assertIs(initialized, reader)
        easyocr_module.Reader.assert_called_once_with(
            ["en"],
            gpu=True,
            verbose=False,
        )

    def test_easyocr_initialization_fails_instead_of_falling_back_to_cpu(self):
        with patch.object(mapping.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                initialize_ocr("easyocr")

    def test_default_ocr_initialization_remains_cpu_paddle(self):
        paddle = Mock()
        with patch.object(mapping, "PaddleOCR", return_value=paddle) as constructor:
            initialized = initialize_ocr()

        self.assertIs(initialized, paddle)
        constructor.assert_called_once_with(
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def test_detects_gallery_cells_from_dark_dividers(self):
        frame = np.full((300, 400, 3), 80, dtype=np.uint8)
        frame[:, 130:134] = 0
        frame[:, 264:268] = 0
        frame[75:79, :] = 0
        frame[151:155, :] = 0

        tiles = detect_gallery_tiles(frame)

        self.assertIsNotNone(tiles)
        self.assertEqual(len(tiles), 9)
        self.assertEqual(tiles[(1, 1)], (134, 79, 263, 150))

    def test_detects_speaker_tile_from_face_in_screen_share_overlay(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        faces = [{"track_id": 1, "x1": 1151, "y1": 34, "x2": 1224, "y2": 107}]

        tiles = detect_picture_in_picture_tile(frame, faces)

        self.assertIsNotNone(tiles)
        tile = tiles[(-1, -1)]
        self.assertEqual(tile, (1042, 0, 1279, 125))
        self.assertEqual(locate_tile(1187.5, 70.5, tiles), (-1, -1))
        observations = associate_faces_with_labels(
            360.5, faces, {(-1, -1): ("Jason Dawson", 0.9)}, tiles
        )
        self.assertEqual(
            [(item.track_id, item.name) for item in observations],
            [(1, "Jason Dawson")],
        )

    def test_ocr_pages_remain_associated_with_their_tile(self):
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        rows.extend(
            [
                "5\t1\t1\t1\t1\t1\t0\t0\t20\t20\t96\tCr",
                "5\t1\t1\t1\t1\t2\t30\t0\t40\t20\t90\tAlice",
                "5\t1\t1\t1\t1\t3\t80\t0\t50\t20\t92\tO'Regan",
                "5\t2\t1\t1\t1\t1\t0\t0\t30\t20\t90\tBob",
                "5\t3\t1\t1\t1\t1\t0\t0\t50\t20\t90\tCrloub",
                "5\t3\t1\t1\t1\t2\t55\t0\t40\t20\t90\tRown",
                "5\t4\t1\t1\t1\t1\t0\t0\t20\t20\t90\tCr",
                "5\t4\t1\t1\t1\t2\t25\t0\t30\t20\t90\tLoub",
                "5\t4\t1\t1\t1\t3\t60\t0\t40\t20\t90\tBrown",
                "5\t5\t1\t1\t1\t1\t0\t0\t40\t20\t90\tBrown",
                "5\t5\t1\t1\t1\t2\t45\t0\t40\t20\t90\tCan",
                "5\t6\t1\t1\t1\t1\t0\t0\t20\t20\t90\tCr",
                "5\t6\t1\t1\t1\t2\t25\t0\t40\t20\t90\tAndrew",
                "5\t6\t1\t1\t1\t3\t70\t0\t40\t20\t90\tBrowr",
                "5\t7\t1\t1\t1\t1\t0\t0\t20\t20\t90\tMayor",
                "5\t7\t1\t1\t1\t2\t25\t0\t40\t20\t90\tJim",
                "5\t7\t1\t1\t1\t3\t70\t0\t40\t20\t90\tMytchre",
                "5\t8\t1\t1\t1\t1\t0\t0\t20\t20\t90\tMayor",
                "5\t8\t1\t1\t1\t2\t25\t0\t40\t20\t90\tJen",
                "5\t8\t1\t1\t1\t3\t70\t0\t40\t20\t90\tMylchre",
                "5\t9\t1\t1\t1\t1\t0\t0\t40\t20\t90\tPierre",
                "5\t9\t1\t1\t1\t2\t45\t0\t40\t20\t90\tJason.Dawson",
                "5\t10\t1\t1\t1\t1\t0\t0\t30\t20\t90\tMay",
                "5\t10\t1\t1\t1\t2\t35\t0\t30\t20\t90\tJim",
                "5\t11\t1\t1\t1\t1\t0\t0\t20\t20\t90\tCr",
                "5\t11\t1\t1\t1\t2\t25\t0\t40\t20\t90\tElwyn",
                "5\t11\t1\t1\t1\t3\t70\t0\t40\t20\t90\tAndree-",
                "5\t12\t1\t1\t1\t1\t0\t0\t60\t20\t90\tJason.Dawson",
                "5\t13\t1\t1\t1\t1\t0\t0\t60\t20\t90\tIason.Dawson",
                "5\t14\t1\t1\t1\t1\t0\t0\t40\t20\t90\tPierre",
                "5\t15\t1\t1\t1\t1\t0\t0\t40\t20\t90\tRown",
                "5\t16\t1\t1\t1\t1\t0\t0\t40\t20\t90\tOwer",
                "5\t17\t1\t1\t1\t1\t0\t0\t40\t20\t90\tOwn",
                "5\t18\t1\t1\t1\t1\t0\t0\t40\t20\t90\tCrMike",
            ]
        )

        labels = _parse_tile_ocr(
            "\n".join(rows),
            [
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (0, 6),
                (0, 7),
                (0, 8),
                (0, 9),
                (0, 10),
                (0, 11),
                (0, 12),
                (0, 13),
                (0, 14),
                (0, 15),
                (0, 16),
                (0, 17),
            ],
        )

        self.assertEqual(labels[(0, 0)][0], "Cr Alice O'Regan")
        self.assertEqual(labels[(0, 1)][0], "Bob")
        self.assertAlmostEqual(labels[(0, 1)][1], 0.9)
        self.assertEqual(labels[(0, 2)][0], "Crloub Rown")
        self.assertEqual(labels[(0, 3)][0], "Cr Loub Brown")
        self.assertEqual(labels[(0, 4)][0], "Brown Can")
        self.assertEqual(labels[(0, 5)][0], "Cr Andrew Browr")
        self.assertEqual(labels[(0, 6)][0], "Mayor Jim Mytchre")
        self.assertEqual(labels[(0, 7)][0], "Mayor Jen Mylchre")
        self.assertEqual(labels[(0, 8)][0], "Pierre Jason.Dawson")
        self.assertEqual(labels[(0, 9)][0], "May Jim")
        self.assertNotIn((0, 10), labels)
        self.assertEqual(labels[(0, 11)][0], "Jason Dawson")
        self.assertEqual(labels[(0, 12)][0], "Iason Dawson")
        self.assertEqual(labels[(0, 12)][1], 0.9)
        self.assertEqual(labels[(0, 13)][0], "Pierre")
        self.assertEqual(labels[(0, 14)][0], "Rown")
        self.assertEqual(labels[(0, 15)][0], "Ower")
        self.assertEqual(labels[(0, 16)][0], "Own")
        self.assertEqual(labels[(0, 17)][0], "CrMike")

    def test_does_not_assign_a_name_when_a_tile_has_multiple_faces(self):
        tiles = {
            (0, 0): (0, 0, 99, 99),
            (0, 1): (100, 0, 199, 99),
        }
        faces = [
            {"track_id": 1, "x1": 10, "y1": 10, "x2": 30, "y2": 30},
            {"track_id": 2, "x1": 40, "y1": 10, "x2": 60, "y2": 30},
            {"track_id": 3, "x1": 110, "y1": 10, "x2": 130, "y2": 30},
        ]
        labels = {(0, 0): ("Alice", 0.9), (0, 1): ("Bob", 0.9)}

        observations = associate_faces_with_labels(1.0, faces, labels, tiles)

        self.assertEqual([(item.track_id, item.name) for item in observations], [(3, "Bob")])

    def test_uses_nearby_tile_readings_when_segment_ocr_is_missing(self):
        observations = [
            FaceObservation(3.5, 7, "Cr Alice Smith", 0.95, 1.0, (0, 0)),
            FaceObservation(4.0, 7, "Alice Smith", 0.92, 1.0, (0, 0)),
        ]
        positions = [
            FacePosition(2.0, 7, (0, 0)),
            FacePosition(3.0, 7, (0, 0)),
        ]
        segment = {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0}

        name, confidence = identify_segment(segment, observations, positions, 1.0)

        self.assertIn(name, {"Cr Alice Smith", "Alice Smith"})
        self.assertGreaterEqual(confidence, 0.8)

    def test_does_not_use_track_history_that_moves_between_tiles(self):
        observations = [
            FaceObservation(10.0, 7, "Alice Smith", 0.95, 1.0, (0, 0)),
            FaceObservation(20.0, 7, "Bob Jones", 0.95, 1.0, (0, 1)),
        ]
        positions = [
            FacePosition(10.0, 7, (0, 0)),
            FacePosition(20.0, 7, (0, 1)),
        ]
        segment = {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0}

        name, confidence = identify_segment(segment, observations, positions, 1.0)

        self.assertEqual((name, confidence), ("Unknown", 0.0))

    def test_accepts_a_high_confidence_local_label_for_a_unique_face(self):
        observations = [
            FaceObservation(1.5, 7, "Cr Lou Brown", 0.85, 1.0, (0, 0)),
        ]
        positions = [FacePosition(1.5, 7, (0, 0))]
        segment = {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0}

        name, confidence = identify_segment(segment, observations, positions, 1.0)

        self.assertEqual(name, "Cr Lou Brown")
        self.assertGreaterEqual(confidence, 0.7)

    def test_rejects_a_low_confidence_single_local_ocr_reading(self):
        observations = [
            FaceObservation(1.5, 7, "Cr Lou Brown", 0.55, 1.0, (0, 0)),
        ]
        positions = [FacePosition(1.5, 7, (0, 0))]
        segment = {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0}

        name, confidence = identify_segment(segment, observations, positions, 1.0)

        self.assertEqual((name, confidence), ("Unknown", 0.0))

    def test_rejects_conflicting_name_variants_on_the_same_tile(self):
        observations = [
            FaceObservation(1.5, 7, "Mayor Jen Mylchre", 0.96, 1.0, (0, 0)),
            FaceObservation(2.5, 7, "Mayor Jen Mylchre", 0.96, 1.0, (0, 0)),
            FaceObservation(3.1, 8, "Mayor Jim Mylchre", 0.9, 1.0, (0, 0)),
            FaceObservation(3.4, 8, "Mayor Jim Mylchre", 0.9, 1.0, (0, 0)),
            FaceObservation(3.7, 8, "Mayor Jim Mylchre", 0.9, 1.0, (0, 0)),
        ]
        positions = [FacePosition(1.5, 7, (0, 0))]
        segment = {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0}

        name, confidence = identify_segment(segment, observations, positions, 1.0)

        self.assertEqual((name, confidence), ("Unknown", 0.0))

    def test_rejects_local_name_conflicting_with_tile_history(self):
        observations = [
            FaceObservation(1.5, 7, "Alice Smith", 0.95, 1.0, (0, 0)),
            FaceObservation(2.5, 7, "Alice Smith", 0.95, 1.0, (0, 0)),
            FaceObservation(3.1, 8, "Bob Jones", 0.95, 1.0, (0, 0)),
            FaceObservation(3.4, 8, "Bob Jones", 0.95, 1.0, (0, 0)),
            FaceObservation(3.7, 8, "Bob Jones", 0.95, 1.0, (0, 0)),
            FaceObservation(4.0, 8, "Bob Jones", 0.95, 1.0, (0, 0)),
            FaceObservation(4.3, 8, "Bob Jones", 0.95, 1.0, (0, 0)),
        ]
        positions = [FacePosition(1.5, 7, (0, 0))]
        segment = {"track_id": 7, "start_seconds": 1.0, "end_seconds": 2.0}

        name, confidence = identify_segment(segment, observations, positions, 1.0)

        self.assertEqual((name, confidence), ("Unknown", 0.0))


if __name__ == "__main__":
    unittest.main()
