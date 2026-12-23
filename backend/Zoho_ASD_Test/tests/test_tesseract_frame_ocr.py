import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from diarization.tesseract_frame_ocr import (
    OCRLine,
    TesseractFrameOCR,
    parse_tsv_lines,
)


TSV_HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\t"
    "top\twidth\theight\tconf\ttext\n"
)


class TesseractFrameOCRTests(unittest.TestCase):
    def test_groups_words_into_name_lines_with_frame_boxes(self):
        tsv = TSV_HEADER + (
            "5\t1\t1\t1\t1\t1\t10\t20\t40\t12\t95\tHanook\n"
            "5\t1\t1\t1\t1\t2\t55\t20\t55\t12\t85\tArekanti\n"
            "5\t1\t1\t1\t1\t3\t115\t20\t10\t12\t90\t&\n"
            "5\t1\t1\t1\t2\t1\t400\t70\t20\t12\t80\tJo\n"
        )

        lines = parse_tsv_lines(tsv)

        self.assertEqual(
            [(line.text, line.box) for line in lines],
            [
                ("Hanook Arekanti", (10, 20, 110, 32)),
                ("Jo", (400, 70, 420, 82)),
            ],
        )
        self.assertEqual(
            [line.word_boxes for line in lines],
            [
                ((10, 20, 50, 32), (55, 20, 110, 32)),
                ((400, 70, 420, 82),),
            ],
        )
        self.assertEqual(
            [line.word_texts for line in lines],
            [("Hanook", "Arekanti"), ("Jo",)],
        )
        self.assertEqual(
            [line.word_confidences for line in lines],
            [(0.95, 0.85), (0.8,)],
        )
        self.assertAlmostEqual(lines[0].confidence, 0.9)
        self.assertAlmostEqual(lines[1].confidence, 0.8)

    def test_raises_explicit_error_when_tesseract_fails(self):
        engine = TesseractFrameOCR(executable="tesseract")
        failure = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout=b"",
            stderr=b"recognition failed",
        )
        with patch(
            "diarization.tesseract_frame_ocr.subprocess.run",
            return_value=failure,
        ):
            with self.assertRaisesRegex(RuntimeError, "recognition failed"):
                engine.read_lines(np.zeros((20, 20, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
